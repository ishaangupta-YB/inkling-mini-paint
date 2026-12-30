"""The clean test of the judge, by the rule written in results_v2/LOG.md before the votes.

    python v2/gate.py VOTES.txt      VOTES.txt: one JSON object a line, {"id", "data": {"v"}}, as read from the page
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agree  # noqa: E402
import judge  # noqa: E402
import pair_judge as pj  # noqa: E402

ROOT = HERE.parent
K = json.load(open(ROOT / "results_v2/votes2_key.json"))
V = {}
for line in open(sys.argv[1]):
    if line.strip().startswith("{"):
        d = json.loads(line)
        if d.get("id") in K:
            V[d["id"]] = d["data"]["v"]
assert set(V) == set(K), f"{len(V)} of {len(K)} votes are in: not finished"
(ROOT / "results_v2/votes2.json").write_text(json.dumps(dict(sorted(V.items())), indent=0))
new = [{"p": p, "request": K[p]["request"], "ask": K[p]["ask"], "win": K[p][v]["png"], "lose": K[p]["R" if v == "L" else "L"]["png"]} for p, v in sorted(V.items()) if v != "="]


def sure(q):  # as in the first check: sorted names, then turned round
    x, y = sorted((q["win"], q["lose"]))
    a, b = (pj.prob_a(pj.MODELS["ds"], pj.show(q["ask"], *o)) for o in ((x, y), (y, x)))
    return None if a is None or b is None else ((a + 1 - b) / 2 if x == q["win"] else (1 - a + b) / 2)


with ThreadPoolExecutor(20) as pool:
    s = list(pool.map(sure, new))
clip, crowd = judge.Clip(), {}
names = sorted({n for q in new for n in (q["win"], q["lose"])})
ask = {q[k]: q["ask"] for q in new for k in ("win", "lose")}
for i in range(0, len(names), 16):
    b = names[i : i + 16]
    crowd.update(zip(b, clip.score([Image.open(pj.PNG / n).convert("RGB") for n in b], [ask[n] for n in b])))
right = lambda p: 1.0 if p > 0.5 else 0.5 if p == 0.5 else 0.0  # noqa: E731
rows = [(q["request"], right(x), 1.0 if crowd[q["win"]] > crowd[q["lose"]] else 0.0) for q, x in zip(new, s) if x is not None]
old, z = agree.load()
old, done = [q for q in old if q["half"] == "check"], json.load(open(pj.OUT))
c = agree.hits(old, z, {"clip": 1.0})
rows1 = [(q["request"], right((done[f"{q['p']}|ds|plain|0"] + done[f"{q['p']}|ds|plain|1"]) / 2), y) for q, (_, y) in zip(old, c)]


def report(name, r):
    out = {"pairs": len(r), "judge": agree.interval([(a, x) for a, x, _ in r]), "clip": agree.interval([(a, y) for a, _, y in r]), "gain": agree.interval([(a, x - y) for a, x, y in r])}
    print(name, out)
    return out


fresh, both = report("new pairs:", rows), report("checking half + new pairs:", rows1 + rows)
one, two = fresh["judge"][0] >= 0.65, both["gain"][1] > 0
print(f"ties {len(K) - len(new)}, unread {sum(x is None for x in s)}; left {sum(v == 'L' for v in V.values())}, right {sum(v == 'R' for v in V.values())}")
print(f"(1) at least 65%: {one}   (2) better than CLIP-L: {two}   ->", "PASSED" if one and two else "NOT PASSED")
(ROOT / "results_v2/gate2.json").write_text(json.dumps({"new": fresh, "both": both, "passed": one and two, "sure": {q["p"]: x for q, x in zip(new, s)}}, indent=1))
