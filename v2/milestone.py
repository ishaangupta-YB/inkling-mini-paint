"""Scores one milestone of the long run: its 160 dev tries against the untrained model's and against the best milestone so far (results_v2/long/best.json).

    python v2/milestone.py runs_v2/long 50      writes results_v2/long/milestone-50.{json,jpg}; resumes
    python v2/milestone.py runs_v2/long 50 --promote     only makes the weights of update 50 a lasting model on the account ($0)
Try k meets try k of the same request, both orders. A try that did not paint loses to one that did. DeepSeek is the training judge;
Kimi K3.1 Pro is the outside examiner: never in the reward, never a teacher. Intervals resample whole requests.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agree  # noqa: E402
import asks  # noqa: E402
import nexus  # noqa: E402
import pair_judge  # noqa: E402

OUT = HERE.parent / "results_v2/long"
JUDGES = {"ds": ("deepseek-v4p1-flash-1214", 4), "kimi": ("kimi-k3p1-pro", 2)}  # name, how many of the four tries


def load(stem):
    import paint
    import render_all

    painter = paint.Painter(HERE.parent / "runs_v2/png", lanes=2)
    done = render_all.paint_file(f"{stem}.jsonl", painter)
    painter.close()
    return {(k.split("|")[3], int(k.split("|")[4])): v for k, v in done.items() if k.split("|")[1] == "corner"}


def promote(folder, n):
    import free
    from fireworks.training.sdk import FireworksClient

    last = [x for x in map(json.loads, open(folder / "snapshots.jsonl")) if x["update"] == n][-1]
    name = f"inkling2-watercolor-v2-u{n:03d}"
    if name in [m["name"].split("/")[-1] for m in free._get(free.account() + "/models").get("models", [])]:
        return print("already there:", name)
    with FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"], base_url=free.API) as c:
        fit = [r for r in c.list_training_session_checkpoints(last["session"]) if r.get("promotable") and f"-{last['snapshot']}-" in r["name"]]
        assert len(fit) == 1, (last, [r["name"] for r in fit])
        c.promote_session_checkpoint(name=fit[0]["name"], output_model_id=name, base_model=free.MODEL)
    print("promoted:", name, "from", fit[0]["name"].split("/")[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("n", type=int)
    p.add_argument("--promote", action="store_true")
    a = p.parse_args()
    folder = Path(a.folder)
    if a.promote:
        return promote(folder, a.n)
    OUT.mkdir(parents=True, exist_ok=True)
    kept = json.loads((OUT / f"milestone-{a.n}.json").read_text()) if (OUT / f"milestone-{a.n}.json").exists() else {}
    earlier = kept.get("against") or json.loads((OUT / "best.json").read_text())["update"]  # a resumed scoring keeps its opponent
    assert earlier < a.n and (folder / f"dev-u{earlier}.jsonl").exists(), earlier
    # every 50 updates we decide whether to go on: there the outside examiner sees all four tries against the best
    tries_of = lambda j, o: 4 if j == "kimi" and o == f"u{earlier}" and a.n % 50 == 0 else JUDGES[j][1]  # noqa: E731
    sets = {"untrained": load(HERE.parent / "runs_v2/base-dev"), f"u{earlier}": load(folder / f"dev-u{earlier}"), "now": load(folder / f"dev-u{a.n}")}
    now, file = sets["now"], OUT / f"milestone-{a.n}.json"
    done, ask = kept.get("answers", {}), {r["id"]: r["ask"] for r in asks.load("dev")}
    ids = sorted({r for r, _ in now})
    show = lambda r, x, y: pair_judge.show(ask[r], Path(x["png"]).name, Path(y["png"]).name)  # noqa: E731
    jobs = [(o, r, k, j, t) for o in sets if o != "now" for r in ids for k in range(4) for j in JUDGES for t in (0, 1)
            if k < tries_of(j, o) and now[r, k]["ok"] and sets[o][r, k]["ok"] and f"{o}|{r}|{k}|{j}|{t}" not in done]  # fmt: skip

    def one(job):
        o, r, k, j, t = job
        x, y = (sets[o][r, k], now[r, k]) if t else (now[r, k], sets[o][r, k])
        got = pair_judge.prob_a(JUDGES[j][0], show(r, x, y))
        return None if got is None else 1 - got if t else got

    with ThreadPoolExecutor(6) as pool:
        for n, ((o, r, k, j, t), got) in enumerate(zip(jobs, pool.map(one, jobs)), 1):
            if got is not None:
                done[f"{o}|{r}|{k}|{j}|{t}"] = round(got, 4)
            if n % 60 == 0:
                file.write_text(json.dumps({"against": earlier, "answers": done}))
    tokens = [x["tokens"] for x in map(json.loads, open(folder / f"dev-u{a.n}.jsonl"))]
    out = {"update": a.n, "painted": sum(v["ok"] for v in now.values()), "of": len(now), "tokens": round(sum(tokens) / len(tokens)), "against": earlier}
    for o in sets:
        for j in JUDGES:
            rows = []
            for r in ids:
                for k in range(tries_of(j, o) if o != "now" else 0):
                    n_, o_ = now[r, k]["ok"], sets[o][r, k]["ok"]
                    x = [done.get(f"{o}|{r}|{k}|{j}|{t}") for t in (0, 1)]
                    if n_ and o_ and None in x:
                        continue
                    s = sum(x) / 2 if n_ and o_ else 0.5 + 0.5 * (n_ - o_)
                    rows.append((r, 1.0 if s > 0.5 else 0.5 if s == 0.5 else 0.0))
            if rows:
                out[f"{j} over {o}"] = [*agree.interval(rows), len(rows)]
    file.write_text(json.dumps({**out, "answers": done}))
    print(json.dumps(out), f"Nexus this month ${nexus.total():.2f}")
    import sheet

    few = ids[::2]  # every second request, try 0, nothing picked
    sheet.grid([(f"{o}: {ask[r][6:]}", sets[o][r, 0]["png"] if sets[o][r, 0]["ok"] else None) for part in (few[:10], few[10:]) for o in sets for r in part], 10, OUT / f"milestone-{a.n}.jpg", 190)


if __name__ == "__main__":
    main()
