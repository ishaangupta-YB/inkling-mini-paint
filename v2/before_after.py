"""After a training run: its dev paintings against the untrained model's, request by request.

    python v2/before_after.py runs_v2/lr5e-5 [--outside 1]     needs dev.painted.json and dev.judged.json; writes FOLDER/versus.json, resumes
Head to head: try k of the run against try k of the untrained model on the same request, k = 0..3, both orders. A try that did not
paint loses to one that did; two such tries tie. DeepSeek is the training judge; GLM did not train; Kimi is the outside examiner
(k < --outside only, it costs more). Intervals resample whole requests.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agree  # noqa: E402
import asks  # noqa: E402
import nexus  # noqa: E402
import pair_judge  # noqa: E402

JUDGES = {**pair_judge.MODELS, "kimi": "kimi-k3p1-pro"}
RUNS = HERE.parent / "runs_v2"


def load(stem, system="corner"):
    """{(request, k): (painted record, scores or {})}"""
    painted, judged = (json.load(open(f"{stem}.{x}.json")) for x in ("painted", "judged"))
    return {(key.split("|")[3], int(key.split("|")[4])): (v, judged.get(key) or {}) for key, v in painted.items() if key.split("|")[1] == system}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--outside", type=int, default=1)
    p.add_argument("--judges", nargs="+", default=list(JUDGES))
    a = p.parse_args()
    out = Path(a.folder) / "versus.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    base, new = load(RUNS / "base-dev"), load(Path(a.folder) / "dev")
    ask = {r["id"]: r["ask"] for r in asks.load("dev")}
    ids = sorted({r for r, _ in new})
    show = lambda r, x, y: pair_judge.show(ask[r], Path(x[0]["png"]).name, Path(y[0]["png"]).name)  # noqa: E731
    pairs = [(r, k) for r in ids for k in range(4) if (r, k) in new and (r, k) in base]
    jobs = [(r, k, j, t) for r, k in pairs for j in a.judges for t in (0, 1) if new[r, k][0]["ok"] and base[r, k][0]["ok"] and (j != "kimi" or k < a.outside) and f"{r}|{k}|{j}|{t}" not in done]

    def one(job):
        r, k, j, turn = job
        x, y = (base[r, k], new[r, k]) if turn else (new[r, k], base[r, k])
        got = pair_judge.prob_a(JUDGES[j], show(r, x, y))
        return None if got is None else 1 - got if turn else got

    with ThreadPoolExecutor(8) as pool:
        for n, ((r, k, j, t), got) in enumerate(zip(jobs, pool.map(one, jobs)), 1):
            if got is not None:
                done[f"{r}|{k}|{j}|{t}"] = round(got, 4)
            if n % 40 == 0 or n == len(jobs):
                out.write_text(json.dumps(done, indent=0))
    print(a.folder, len(ids), "requests")
    for name, x in (("untrained", base), ("trained", new)):
        print(f"  {name:10} painted {sum(v[0]['ok'] for v in x.values())} of {len(x)}")
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    for what in ("glm_subject", "glm_paint", "glm_appeal", "ds_subject", "ds_paint", "ds_appeal", "clip"):
        rows = []
        for r in ids:
            old, now = ([v[1][what] for (q, _), v in x.items() if q == r and v[1].get(what) is not None] for x in (base, new))
            if old and now:
                rows.append((r, mean(now) - mean(old), mean(old), mean(now)))
        print(f"  {what:12} untrained {mean([x[2] for x in rows]):.3f} trained {mean([x[3] for x in rows]):.3f} change {agree.interval([x[:2] for x in rows])}")
    for j in a.judges:
        both, every, unread = [], [], 0
        for r, k in pairs:
            n, o = new[r, k][0]["ok"], base[r, k][0]["ok"]
            if n and o:
                x = [done.get(f"{r}|{k}|{j}|{t}") for t in (0, 1)]
                if j == "kimi" and k >= a.outside:
                    continue
                if None in x:
                    unread += 1
                    continue
                s = sum(x) / 2
                w = 1.0 if s > 0.5 else 0.5 if s == 0.5 else 0.0
                both.append((r, w))
            else:
                w = 0.5 if n == o else float(n)
                if j == "kimi" and k >= a.outside:
                    continue
            every.append((r, w))
        if both:
            print(f"  {j:5} trained preferred: {len(both)} painted pairs {agree.interval(both)}; with failures {len(every)} {agree.interval(every)}; unread {unread}")
    print(f"Nexus this month ${nexus.total():.2f}")


if __name__ == "__main__":
    main()
