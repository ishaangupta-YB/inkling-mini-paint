"""After the gate: do two weak signals together agree better with the owner? EXPLORATORY, on votes already seen. Proves nothing by itself.

A blend has one number to learn (how much CLIP-L counts beside DeepSeek); it is learned on nine tenths of the requests and scored on the rest.
"""
import collections
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agree  # noqa: E402
import pair_judge as pj  # noqa: E402

R = HERE.parent / "results_v2"
pairs, z = agree.load()
d = json.load(open(pj.OUT))
raw = {Path(json.load(open(HERE.parent / "runs_v2/voted.painted.json"))[k]["png"]).name: v["clip"] for k, v in json.load(open(R / "votes/judged.json")).items()}
L = lambda p: max(-4, min(4, math.log((p + 1e-4) / (1 - p + 1e-4))))  # noqa: E731
rows = [{"r": q["request"], "own": q["kind"] == "own", "ds": L((d[f"{q['p']}|ds|plain|0"] + d[f"{q['p']}|ds|plain|1"]) / 2), "clip": raw[q["win"]] - raw[q["lose"]]} for q in pairs]
K, V, G = (json.load(open(R / f)) for f in ("votes2_key.json", "votes2.json", "gate2.json"))
file = HERE.parent / "runs_v2/clip2.json"
if not file.exists():
    import judge
    from PIL import Image

    c, out = judge.Clip(), {}
    for p, k in K.items():
        for s, x in zip("LR", c.score([Image.open(pj.PNG / k[s]["png"]).convert("RGB") for s in "LR"], [k["ask"]] * 2)):
            out[k[s]["png"]] = x
    file.write_text(json.dumps(out))
c2 = json.loads(file.read_text())
rows += [{"r": K[p]["request"], "own": True, "ds": L(x), "clip": c2[K[p][V[p]]["png"]] - c2[K[p]["R" if V[p] == "L" else "L"]["png"]]} for p, x in G["sure"].items()]
hit = lambda x: 1.0 if x > 0 else 0.5 if x == 0 else 0.0  # noqa: E731
grid = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3]


def fit(part):  # the weight with the best log-likelihood after one common scale
    best = None
    for w in grid:
        for s in (0.1, 0.2, 0.3, 0.5, 0.8):
            ll = sum(-math.log1p(math.exp(-s * (q["ds"] + w * q["clip"]))) for q in part)
            best = max(best or (-1e9, 0), (ll, w))
    return best[1]


ids = sorted({q["r"] for q in rows})
random.Random(3).shuffle(ids)
fold = {r: i % 10 for i, r in enumerate(ids)}
w = {f: fit([q for q in rows if fold[q["r"]] != f]) for f in range(10)}
print("pairs", len(rows), "weights learned", collections.Counter(w.values()))
for name, sel in (("all", lambda q: True), ("two of our own", lambda q: q["own"])):
    s = [q for q in rows if sel(q)]
    b = [(q["r"], hit(q["ds"] + w[fold[q["r"]]] * q["clip"])) for q in s]
    a, c = [(q["r"], hit(q["ds"])) for q in s], [(q["r"], hit(q["clip"])) for q in s]
    gain = lambda x, y: agree.interval([(r, i - j) for (r, i), (_, j) in zip(x, y)])  # noqa: E731
    print(f"{name} ({len(s)}): DeepSeek {agree.interval(a)}  CLIP {agree.interval(c)}  blend {agree.interval(b)}  blend-CLIP {gain(b, c)}  blend-DeepSeek {gain(b, a)}")
same = [q for q in rows if q["own"] and hit(q["ds"]) == hit(q["clip"])]
print("our own pairs where both signals point the same way:", len(same), "of", sum(q["own"] for q in rows), agree.interval([(q["r"], hit(q["ds"])) for q in same]))
