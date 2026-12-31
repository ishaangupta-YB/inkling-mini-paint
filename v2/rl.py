"""GRPO on the free tier: the model paints, DeepSeek compares the paintings of a group two by two, the better ones are made likelier.

    python v2/rl.py runs_v2/lr5e-5 --lr 5e-5 --updates 20        starts, or goes on from the last save in that folder
One update: 8 requests x 8 tries from the current weights -> paint -> compare all pairs in both orders -> one clipped step.
Reward of a try = the share of its siblings it beats (a program that gave no painting loses to every painting) + a small bonus for
being unlike them. Advantage = (reward - group mean) / 0.25: a fixed number, so a near-tie stays a whisper.
Our own failures (renderer, judge) are left out, never scored 0. Nothing here is billed: the run is free, the judge is on Nexus.
"""
import argparse
import itertools
import json
import random
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import asks  # noqa: E402
import free  # noqa: E402
import nexus  # noqa: E402
import paint  # noqa: E402
import pair_judge  # noqa: E402

JUDGE, SCALE, UNLIKE = pair_judge.MODELS["ds"], 0.25, 0.25
CLIP_LOW, CLIP_HIGH = 0.20, 0.28
LONG = 5500  # the rehearsal at 1e-4 let programs grow until 10 of 64 were cut off: above this many tokens a try pays, up to LONG_COST at the limit
LONG_COST = 0.25


def schedule(updates, prompts, seed=0):
    """The same requests in the same order for every run. The vote requests stay out, so the votes remain a fair test of the judge."""
    out_of = {i for f in ("vote_requests", "vote2_requests") for i in json.load(open(HERE / f"data/{f}.json"))}
    pool, rng, out = [r for r in asks.load("train") if r["id"] not in out_of], random.Random(seed), []
    while len(out) < updates * prompts:
        rng.shuffle(pool)
        out += pool
    return [out[u * prompts : (u + 1) * prompts] for u in range(updates)]


def rewards(tries, wins, far=None):
    """tries: [{ok, infra}], wins: {(i, j): probability that i beats j} for painted pairs i < j. Returns a reward or None for each try."""
    out = []
    for i, a in enumerate(tries):
        got = []
        for j, b in enumerate(tries):
            if i == j or a["infra"] or b["infra"]:
                continue
            if a["ok"] and b["ok"]:
                p = wins.get((min(i, j), max(i, j)))
                if p is not None:
                    got.append(p if i < j else 1 - p)
            else:
                got.append(0.5 + 0.5 * (a["ok"] - b["ok"]))
        out.append(None if a["infra"] or len(got) < 3 else st.mean(got) + (UNLIKE * far[i] if far and a["ok"] else 0.0))
    return out


def length_cost(n, limit, start=LONG):
    """0 up to `start` tokens, then a straight line to LONG_COST at the limit."""
    return LONG_COST * min(1.0, max(0.0, (n - start) / (limit - start)))


def trouble(lines):
    """Why the run should stop, from the last ten updates, or None."""
    last = lines[-10:]
    if len(last) < 10:
        return None
    mean = lambda k: st.mean(x[k] for x in last)  # noqa: E731
    if mean("painted") < 0.90:
        return f"only {mean('painted'):.0%} of the programs painted over ten updates"
    if mean("unlike") < 0.08:
        return f"the tries of a request look alike: {mean('unlike'):.3f}, it was 0.13 at the start"
    share = lambda k: st.mean(x[k] / x.get("of", 64) for x in last)  # noqa: E731  (older lines: always 64 tries)
    if share("cut_off") > 6 / 64:
        return f"{share('cut_off'):.0%} of the programs are cut off, over ten updates"
    if share("left_out") > 16 / 64:
        return f"{share('left_out'):.0%} of the tries had to be left out, over ten updates"
    return None


def advantages(r):
    known = [x for x in r if x is not None]
    if len(known) < 4 or max(known) - min(known) < 1e-9:
        return [None] * len(r)
    mean = st.mean(known)
    return [None if x is None else (x - mean) / SCALE for x in r]


def datum(prompt, tokens, logprobs, advantage):
    from fireworks.training import sdk

    whole, before = list(prompt) + list(tokens), len(prompt) - 1
    n = len(whole) - 1
    assert len(tokens) == len(logprobs) and n == before + len(tokens)
    box = lambda data, kind: sdk.TensorData(data=data, dtype=kind, shape=[n])  # noqa: E731
    return sdk.Datum(model_input=sdk.ModelInput.from_ints(whole[:-1]), loss_fn_inputs={
        "target_tokens": box(whole[1:], "int64"), "logprobs": box([0.0] * before + [float(x) for x in logprobs], "float32"),
        "advantages": box([0.0] * before + [float(advantage)] * len(tokens), "float32"), "response_mask": box([0] * before + [1] * len(tokens), "int64")})  # fmt: skip


class Eyes:
    """CLIP-L: how unlike its siblings a painting is, and how well it fits the request (written down only, never rewarded)."""

    def __init__(self):
        import judge

        import torch

        torch.set_num_threads(2)  # with all four, torch and the browsers fight for the machine and both crawl
        self.clip = judge.Clip()

    def __call__(self, pngs, ask):
        from PIL import Image

        torch = self.clip.torch
        with self.clip.lock:
            v = self.clip.pictures([Image.open(p).convert("RGB") for p in pngs])
            own = self.clip.texts([ask])[0]
        fit = [float(100 * x @ own - (100 * x @ self.clip.crowd.T).topk(20).values.mean()) for x in v]
        apart = 1 - v @ v.T
        far = (apart.sum(1) / max(1, len(pngs) - 1)).tolist() if len(pngs) > 1 else [0.0]
        assert torch.isfinite(v).all()
        return far, fit


def compare(pool, tries, ask):
    """{(i, j): probability that i beats j}, both orders averaged; a pair with an unread answer is missing."""
    ok = [i for i, t in enumerate(tries) if t["ok"]]
    pairs = list(itertools.combinations(ok, 2))
    name = lambda i: Path(tries[i]["png"]).name  # noqa: E731
    a = [pool.submit(pair_judge.prob_a, JUDGE, pair_judge.show(ask, name(i), name(j))) for i, j in pairs]
    b = [pool.submit(pair_judge.prob_a, JUDGE, pair_judge.show(ask, name(j), name(i))) for i, j in pairs]
    out = {}
    for pair, x, y in zip(pairs, a, b):
        x, y = x.result(), y.result()
        if x is not None and y is not None:
            out[pair] = 0.5 if tries[pair[0]]["png"] == tries[pair[1]]["png"] else (x + 1 - y) / 2
    return out


def one_group(run, painter, eyes, pools, system, row, group, max_tokens, temperature=1.0):
    ids = run.prompt([{"role": "system", "content": system}, {"role": "user", "content": row["ask"]}])

    def two(_):
        got = run.ask(ids, 2, max_tokens, temperature)
        done = []
        for tokens, logprobs, stop in got:
            reply = run.text(tokens)
            p = painter.paint(reply)
            done.append({"tokens": tokens, "logprobs": logprobs, "stop": stop, "reply": reply, "ok": p.ok, "infra": p.infra, "png": p.png if p.ok else None, "why": p.why})
        return done

    tries = [t for part in pools["sample"].map(two, range(group // 2)) for t in part]
    ok = [t for t in tries if t["ok"]]
    far, fit = eyes([t["png"] for t in ok], row["ask"]) if ok else ([], [])
    for t, d, f in zip(ok, far, fit):
        t["far"], t["fit"] = d, f
    wins = compare(pools["judge"], tries, row["ask"])
    r = rewards(tries, wins, [t.get("far", 0.0) for t in tries])
    r = [x if x is None or not t["ok"] else x - length_cost(len(t["tokens"]), max_tokens) for x, t in zip(r, tries)]
    for t, x, a in zip(tries, r, advantages(r)):
        t["reward"], t["advantage"] = x, a
    return ids, tries, wins


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--calls", type=int, default=24)
    p.add_argument("--dev", type=int, default=4, help="tries on each dev request after the last update; 0 = none")
    p.add_argument("--dev-every", type=int, default=0, help="the same dev tries also after every so many updates; needs to be a multiple of --save-every")
    p.add_argument("--dev-only", type=int, help="this many dev requests")
    a = p.parse_args()
    from fireworks.training import sdk
    from training.utils.client import GradAccNormalization

    folder = Path(a.folder)
    folder.mkdir(parents=True, exist_ok=True)
    book = folder / "state.json"
    state = json.loads(book.read_text()) if book.exists() else {"lr": a.lr, "done": 0, "saved": None}
    assert state["lr"] == a.lr, "this folder belongs to a run with another learning rate"
    system = (HERE / "system_corner.txt").read_text()
    plan = schedule(a.updates, a.prompts)
    eyes, painter = Eyes(), paint.Painter(HERE.parent / "runs_v2/png", lanes=4)
    pools = {"sample": ThreadPoolExecutor(a.calls), "judge": ThreadPoolExecutor(24)}
    with free.FreeRun() as run, open(folder / "tries.jsonl", "a", buffering=1) as log, open(folder / "metrics.jsonl", "a", buffering=1) as metrics:
        def look_at_dev(n):
            """Writes the dev tries of the current weights; a second call only fills what is missing."""
            dev, file = asks.load("dev")[: a.dev_only], folder / (f"dev-u{n}.jsonl" if n else "dev.jsonl")
            have = {(r["id"], r["k"]) for r in map(json.loads, open(file))} if file.exists() else set()
            lock = threading.Lock()

            def look(job):
                row, k = job
                got = run.ask(run.prompt([{"role": "system", "content": system}, {"role": "user", "content": row["ask"]}]), 2, a.max_tokens)
                with lock, open(file, "a") as f:
                    for i, (tokens, _, stop) in enumerate(got):
                        f.write(json.dumps({**row, "system": "corner", "effort": 0.0, "model": f"{folder.name}-u{n}" if n else folder.name, "k": k + i, "tokens": len(tokens), "stop": stop, "reply": run.text(tokens)}) + "\n")

            list(pools["sample"].map(look, [(r, k) for k in range(0, a.dev, 2) for r in dev if (r["id"], k) not in have]))
            if n:
                file.with_suffix(".done").touch()
            print("dev tries written:", file, flush=True)

        def publish(name, n):
            """New weights for the next tries; noted, so that a milestone can be turned into a lasting model later."""
            run.snapshot(name)
            with open(folder / "snapshots.jsonl", "a") as f:
                f.write(json.dumps({"update": n, "session": run.service.training_session_name, "snapshot": name}) + "\n")

        try:
            if state["saved"]:
                run.client.load_state_with_optimizer(state["saved"]).result()
                publish(f"u{state['done']}r{int(time.time()) % 100000}", state["done"])
                print("going on after update", state["done"], flush=True)
                if a.dev and a.dev_every and state["done"] % a.dev_every == 0 and not (folder / f"dev-u{state['done']}.done").exists():
                    look_at_dev(state["done"])
            for u in range(state["done"], a.updates):
                begun = time.time()
                with ThreadPoolExecutor(a.prompts) as groups:
                    done = list(groups.map(lambda row: one_group(run, painter, eyes, pools, system, row, a.group, a.max_tokens), plan[u]))
                sampled = time.time() - begun
                steps, trained, batch = [], 0, []
                for row, (ids, tries, wins) in zip(plan[u], done):
                    data = [datum(ids, t["tokens"], t["logprobs"], t["advantage"]) for t in tries if t["advantage"] is not None]
                    batch += data
                    trained += len(data)
                    for k, t in enumerate(tries):
                        log.write(json.dumps({"update": u, "id": row["id"], "ask": row["ask"], "k": k, "n": len(t["tokens"]), **{x: t.get(x) for x in ("ok", "infra", "why", "stop", "png", "reward", "advantage", "far", "fit", "reply")}}) + "\n")
                if batch:  # one call, as in Fireworks' recipe: every call waits in the free tier's queue by itself (v2/test_batch.py)
                    steps.append(run.client.forward_backward(batch, "ppo", loss_fn_config={"clip_low_threshold": 1 - CLIP_LOW, "clip_high_threshold": 1 + CLIP_HIGH}))
                if not steps:
                    raise SystemExit("STOP: no group could be used. Nothing was changed.")
                results = [s.result() for s in steps]
                step = run.client.optim_step(sdk.AdamParams(learning_rate=a.lr, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.0, grad_clip_norm=1.0), grad_accumulation_normalization=GradAccNormalization.NUM_LOSS_TOKENS, emit_grad_norm_metrics=True).result()
                publish(f"u{u + 1}r{int(begun) % 100000}", u + 1)
                every = [t for _, tries, _ in done for t in tries]
                fair = [t for t in every if not t["infra"]]
                mean = lambda key: round(st.mean([t[key] for t in every if t.get(key) is not None] or [0]), 4)  # noqa: E731
                line = {"update": u + 1, "of": len(every), "painted": round(sum(t["ok"] for t in fair) / max(1, len(fair)), 3), "left_out": len(every) - trained, "unlike": mean("far"), "clip_fit": mean("fit"), "tokens": round(st.mean(len(t["tokens"]) for t in every)),
                        "cut_off": sum(t["stop"] == "length" for t in every), "sure": round(st.mean([abs(p - 0.5) * 2 for _, _, w in done for p in w.values()] or [0]), 3), "secs": round(time.time() - begun), "secs_tries": round(sampled),
                        "nexus": round(nexus.total(), 2), "step": {k: v for k, v in (getattr(step, "metrics", None) or {}).items() if isinstance(v, (int, float))}, "loss": {k: v for k, v in (getattr(results[0], "metrics", None) or {}).items() if isinstance(v, (int, float))}}  # fmt: skip
                metrics.write(json.dumps(line) + "\n")
                print({k: v for k, v in line.items() if k not in ("step", "loss")}, flush=True)
                if (u + 1) % a.save_every == 0 or u + 1 == a.updates:
                    state.update(done=u + 1, saved=str(run.client.save_state(f"s{u + 1}r{int(begun) % 100000}").result().path))
                    fresh = book.with_suffix(".new")  # written whole, then swapped: a stop in between cannot leave half a file
                    fresh.write_text(json.dumps(state))
                    fresh.replace(book)
                    print("saved", state["saved"], flush=True)
                    if a.dev and a.dev_every and (u + 1) % a.dev_every == 0:
                        look_at_dev(u + 1)
                if line["painted"] < 0.75:
                    raise SystemExit("STOP: fewer than 75% of the programs paint.")
                why = a.dev_every and trouble([json.loads(x) for x in open(folder / "metrics.jsonl")])
                if why:
                    raise SystemExit("STOP: " + why)
            if a.dev and not a.dev_every:
                look_at_dev(None)
        finally:
            for pool in pools.values():
                pool.shutdown(wait=False, cancel_futures=True)
            painter.close()


if __name__ == "__main__":
    main()
