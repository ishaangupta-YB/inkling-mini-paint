"""Two milestones of the long run against each other, same rules and judges as milestone.py.

    nice python v2/head_to_head.py runs_v2/long 50 75      writes results_v2/long/u75-vs-u50.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import agree
import asks
import milestone
import nexus
import pair_judge

folder, old, new = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
before, now = (milestone.load(folder / f"dev-u{n}") for n in (old, new))
ask = {r["id"]: r["ask"] for r in asks.load("dev")}
out = {"new": new, "old": old}


def score(job):
    r, k, model = job
    n, o = now[r, k], before[r, k]
    if not (n["ok"] and o["ok"]):
        return r, 0.5 + 0.5 * (n["ok"] - o["ok"])
    show = lambda x, y: pair_judge.show(ask[r], Path(x["png"]).name, Path(y["png"]).name)  # noqa: E731
    a, b = pair_judge.prob_a(model, show(n, o)), pair_judge.prob_a(model, show(o, n))
    if a is None or b is None:
        return None
    s = (a + 1 - b) / 2
    return r, 1.0 if s > 0.5 else 0.5 if s == 0.5 else 0.0


for j, (model, tries) in milestone.JUDGES.items():
    with ThreadPoolExecutor(6) as pool:
        rows = [x for x in pool.map(score, [(r, k, model) for r, k in sorted(now) if k < tries]) if x]
    out[f"{j}: new over old"] = [*agree.interval(rows), len(rows)]
(milestone.OUT / f"u{new}-vs-u{old}.json").write_text(json.dumps(out))
print(json.dumps(out), f"Nexus this month ${nexus.total():.2f}")
