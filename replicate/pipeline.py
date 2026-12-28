"""The whole experiment, one command a phase. Everything runs on the free tier; finished steps are skipped, so after a
crash or a restart the same command goes on where it stopped.

    python replicate/pipeline.py prepare     # wordings, baselines, 8 tries of every request, the SFT data set
    python replicate/pipeline.py train       # SFT, a two-update rehearsal, then RL
    python replicate/pipeline.py finish      # picks the best update on dev, opens the test once, writes results/REPORT.md
    python replicate/pipeline.py status

results/state.json remembers what is done and which checkpoints belong to it. It is small and meant to be committed: the
checkpoints live on Fireworks for about 30 days, so with this file any machine can go on.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wcfw  # noqa: E402

ROOT = wcfw.ROOT
RUNS, RESULTS, DATA = ROOT / "runs", ROOT / "results", ROOT / "replicate/data"
STATE = RESULTS / "state.json"


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def done(name, value):
    state = load() | {name: value}
    RESULTS.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1) + "\n")
    print(f"[done] {name}: {json.dumps(value)[:300]}", flush=True)


def step(name):
    def wrap(fn):
        def run():
            if name in load():
                print(f"[skip] {name}", flush=True)
            else:
                print(f"[start] {name}", flush=True)
                done(name, fn())

        return run

    return wrap


@step("wordings")
def wordings():
    import s1_prompts
    from wcfw import task

    if not task.VIEWS.exists():
        s1_prompts.expand(3)
    return {"things": len(json.loads(task.VIEWS.read_text())), "training_requests": len(task.rows("train"))}


@step("baseline")
def baseline():
    import s2_sample

    return s2_sample.main(["--split", "test", "dev", "wide", "--k", "8", "--examiner", "test", "--out", str(RUNS / "base-{split}.jsonl"), "--pictures", str(RUNS / "pics/base-{split}")])


@step("raw")
def raw():
    import s2_sample

    return s2_sample.main(["--split", "train", "--k", "8", "--out", str(RUNS / "base-{split}.jsonl")])


@step("sft_data")
def sft_data():
    import s3_sft_data

    return s3_sft_data.main([str(RUNS / "base-train.jsonl"), "--keep", "2", "--out", str(DATA / "sft.jsonl")])


@step("smoke")
def smoke():
    """Two tiny RL updates from the SFT model: every part of the RL loop meets the real service before the long run."""
    import s5_rl

    shutil.rmtree(RUNS / "smoke", ignore_errors=True)  # a rehearsal that was cut off begins again
    result = s5_rl.main(["--run-dir", str(RUNS / "smoke"), "--smoke", "--init", load()["sft"]["final_training_checkpoint"]])
    assert result["steps"] == 2, result
    return {"steps": result["steps"]}


@step("sft")
def sft():
    import s4_sft

    return s4_sft.main([str(DATA / "sft.jsonl"), "--run-dir", str(RUNS / "sft")])


# A free-tier update is almost all waiting in line: 13 minutes for 5 seconds of work in the rehearsal. The wait is per call and
# not per try, so few large updates learn from as many tries as many small ones in a fraction of the time. The learning rate
# is higher too: at 6e-5 ten updates moved nothing (dev reward 0.341 -> 0.340). A save takes seconds, so every update is saved;
# 32 tries at a time, because 64 ran into the free tier's rate limit.
RL_PLAN = ["--updates", "40", "--prompts", "64", "--group", "8", "--lr", "2e-4", "--save-every", "1", "--eval-every", "2", "--concurrency", "32"]


# Run 1 (above) did not learn. Run 2 starts from round 3 of "learn from your own best" and makes many small updates, as the
# blog did (about 114 of 64 tries), with the better judge.
RL2_PLAN = ["--taste", "--updates", "120", "--prompts", "16", "--group", "8", "--lr", "5e-5", "--save-every", "4", "--eval-every", "10", "--concurrency", "32", "--seed", "1"]


def rl2():
    """Not a recorded step: run it again after a stop, it goes on from its last save."""
    import s5_rl
    from wcfw import freerun

    folder = RUNS / "rl2"
    start = ["--resume"] if freerun.latest(folder) else ["--init", load()["sft3"]["final_training_checkpoint"], *RL2_PLAN]
    return s5_rl.main(["--run-dir", str(folder), *start])


@step("rl")
def rl():
    import s5_rl
    from wcfw import freerun

    folder = RUNS / "rl"
    if freerun.latest(folder):
        result = s5_rl.main(["--run-dir", str(folder), "--resume"])
    else:
        result = s5_rl.main(["--run-dir", str(folder), "--init", load()["sft"]["final_training_checkpoint"], *RL_PLAN])
    curve = {}
    for line in open(folder / "metrics.jsonl"):
        m = json.loads(line)
        if "eval/read" in m:
            curve[str(int(m["rollout/step"]))] = round(m["eval/read"], 4)
    return {"steps": result["steps"], "final_training_checkpoint": result["final_training_checkpoint"], "dev_curve": curve}


def snapshots():
    """{update: training checkpoint} of the RL run."""
    from training.utils.checkpoint_manifest import DATALOADER_BASE_NAME, read_manifest

    states, _ = read_manifest(str(RUNS / "rl" / DATALOADER_BASE_NAME))
    return {state.step: ref for ref, state in states.items()}


FINAL_TRIES = 24


@step("choice2")
def choice2():
    """Which save of RL run 2? The last one and the two best by the running dev check, measured on dev by the examiner."""
    import s2_sample

    saved = json.loads((RUNS / "rl2/dataloader.json").read_text())["checkpoints"]
    at = {state["step"]: ref for ref, state in saved.items()}
    curve = {}
    for line in open(RUNS / "rl2/metrics.jsonl"):
        m = json.loads(line)
        if "eval/reward" in m:
            curve.setdefault(int(m["rollout/step"]), []).append(m["eval/reward"])
    curve = {u: sum(v) / len(v) for u, v in curve.items() if u in at}
    last = max(at)
    tried = {}
    for u in [last, *[u for u in sorted(curve, key=lambda u: -curve[u]) if u != last][:2]]:
        r = s2_sample.main(["--split", "dev", "--k", "8", "--examiner", "test", "--checkpoint", at[u], "--out", str(RUNS / f"rl2-{u}-dev.jsonl"), "--pictures", str(RUNS / f"pics/rl2-{u}-dev")])
        tried[u] = r[0]["read"]
    pick = max(tried, key=lambda u: (tried[u], u))
    return {"dev_read": tried, "update": pick, "checkpoint": at[pick]}


@step("final2")
def final2():
    """Opens the blog's 34 things and the 93 wide ones, once, for the chosen model."""
    import s2_sample

    return s2_sample.main(["--split", "test", "wide", "--k", str(FINAL_TRIES), "--threads", "5", "--examiner", "test", "--checkpoint", load()["choice2"]["checkpoint"], "--out", str(RUNS / "final-{split}.jsonl"), "--pictures", str(RUNS / "pics/final-{split}")])


@step("choice")
def choice():
    """The three best updates by the running dev check are measured again on dev, with more tries and the real examiner."""
    import s2_sample

    saved, curve = snapshots(), {int(k): v for k, v in load()["rl"]["dev_curve"].items()}
    best = sorted((s for s in saved if s in curve), key=lambda s: -curve[s])[:3] or [max(saved)]
    tried = {}
    for s in best:
        r = s2_sample.main(["--split", "dev", "--k", "8", "--examiner", "test", "--checkpoint", saved[s], "--out", str(RUNS / f"rl-{s}-dev.jsonl")])
        tried[s] = r[0]["read"]
    pick = max(tried, key=tried.get)
    return {"dev_read": tried, "update": pick, "checkpoint": saved[pick]}


@step("final")
def final():
    import s2_sample

    ref = load()["choice"]["checkpoint"]
    sft_ref = load()["sft"]["final_training_checkpoint"]
    out = s2_sample.main(["--split", "test", "wide", "--k", "24", "--examiner", "test", "--checkpoint", ref, "--out", str(RUNS / "rl-{split}.jsonl"), "--pictures", str(RUNS / "pics/rl-{split}")])
    return {"rl": out, "sft": s2_sample.main(["--split", "test", "wide", "--k", "8", "--examiner", "test", "--checkpoint", sft_ref, "--out", str(RUNS / "sft-{split}.jsonl")])}


@step("report")
def report():
    from s6_compare import by_thing, compare

    lines, results = ["# Results", "", "Share of paintings that SigLIP2, never used in training, names correctly. Intervals: 95%, drawn over things.", "", "| Test | Things | Untrained | After SFT | After RL | Gain of RL over untrained |", "|---|---|---|---|---|---|"], {}
    for split, label in (("test", "the blog's 34 things"), ("wide", "93 more things")):
        base, sft_, rl_ = (by_thing(RUNS / f"{who}-{split}.jsonl") for who in ("base", "sft", "rl"))
        a, b = compare(base, sft_), compare(base, rl_)
        results[split] = {"sft": a, "rl": b}
        lines.append(f"| {label} | {b['things']} | {b['a']:.3f} | {a['b']:.3f} | **{b['b']:.3f}** ({b['b_95'][0]:.3f} to {b['b_95'][1]:.3f}) | {b['gain']:+.3f} ({b['gain_95'][0]:+.3f} to {b['gain_95'][1]:+.3f}) |")
    lines += ["", "The blog on its 34 things: 0.234 untrained, 0.637 after round 20.", f"Chosen on dev: update {load()['choice']['update']}."]
    (RESULTS / "REPORT.md").write_text("\n".join(lines) + "\n")
    for name in ("base-test", "rl-test"):
        if (RUNS / "pics" / name).exists():
            shutil.make_archive(str(RUNS / name), "zip", RUNS / "pics" / name)
    return results


PHASES = {"prepare": [wordings, baseline, raw, sft_data], "train": [sft, smoke, rl], "finish": [choice, final, report], "finish2": [choice2, final2]}

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what == "status":
        for name, value in load().items():
            print(f"{name}: {json.dumps(value)[:400]}")
    elif what in PHASES:
        for one in PHASES[what]:
            one()
    else:
        raise SystemExit(__doc__)
