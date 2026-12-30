"""How often the judges pick what the owner picked. Candidates are chosen on one half of the requests, checked once on the other.

    python v2/agree.py            the choosing half only
    python v2/agree.py --check    also the checking half, for the winner and for CLIP-L alone
Every score is first put on one scale (z over all voted paintings). Ties and repeats are left out. Intervals: requests drawn again.
"""
import collections
import itertools
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QS = ("subject", "paint", "appeal")


def load(judged="runs_v2/voted.judged.json"):
    K, V = (json.load(open(ROOT / f"results_v2/{f}.json")) for f in ("votes_key", "votes"))
    P, J = json.load(open(ROOT / "runs_v2/voted.painted.json")), json.load(open(ROOT / judged))
    raw = {Path(P[k]["png"]).name: v for k, v in J.items()}
    z = {}
    for c in sorted({c for v in raw.values() for c in v}):
        x = [v[c] for v in raw.values() if v.get(c) is not None]
        m, s = st.mean(x), st.pstdev(x)
        for n, v in raw.items():
            z.setdefault(n, {})[c] = 0.0 if v.get(c) is None else (v[c] - m) / s
    pairs = [{"p": p, "request": k["request"], "half": V[p]["half"], "win": k[V[p]["v"]]["png"], "lose": k["R" if V[p]["v"] == "L" else "L"]["png"],
              "kind": "open" if k["L"]["model"] != k["R"]["model"] else "own"} for p, k in K.items() if V[p]["v"] != "=" and not k["again"]]  # fmt: skip
    return pairs, z


def hits(pairs, z, w):
    f = lambda n: sum(a * z[n][c] for c, a in w.items())  # noqa: E731
    return [(q["request"], 1.0 if f(q["win"]) > f(q["lose"]) else 0.5 if f(q["win"]) == f(q["lose"]) else 0.0) for q in pairs]


def interval(rows, n=4000, seed=0):
    by = collections.defaultdict(list)
    for r, x in rows:
        by[r].append(x)
    k, rng = list(by), random.Random(seed)
    b = sorted(st.mean([x for r in rng.choices(k, k=len(k)) for x in by[r]]) for _ in range(n))
    return round(st.mean(x for _, x in rows), 3), round(b[int(n * 0.025)], 3), round(b[int(n * 0.975)], 3)


def candidates():
    """Fixed before any result: judges {GLM, DeepSeek, both} x four weightings of the questions x CLIP-L's share {0, .25, .5}."""
    out = {"clip": {"clip": 1.0}}
    for who, (name, q), c in itertools.product((("glm",), ("ds",), ("glm", "ds")), {"plan": (0.4, 0.3, 0.3), "even": (1 / 3,) * 3, "subject": (0.6, 0.2, 0.2), "beauty": (0.2, 0.4, 0.4)}.items(), (0, 0.25, 0.5)):
        w = {f"{j}_{k}": (1 - c) * a / len(who) for j in who for k, a in zip(QS, q)}
        out["+".join(who) + f" {name} clip {c}"] = {**w, **({"clip": c} if c else {})}
    return out


if __name__ == "__main__":
    pairs, z = load()
    a, b = ([q for q in pairs if q["half"] == h] for h in ("choose", "check"))
    print("choosing half:", len(a), "pairs; checking half:", len(b))
    C = candidates()
    score = {n: interval(hits(a, z, w)) for n, w in C.items()}
    for c in sorted(next(iter(z.values()))):
        print(f"  alone {c:12}", interval(hits(a, z, {c: 1.0})))
    top = sorted(score, key=lambda n: -score[n][0])
    for n in top[:8] + ["clip"]:
        print(f"  {n:28}", score[n])
    if "--check" in sys.argv:
        n = top[0]
        for name, sel in (("all", lambda q: True), ("two of our own", lambda q: q["kind"] == "own"), ("against an open model", lambda q: q["kind"] == "open")):
            s = [q for q in b if sel(q)]
            h, c = hits(s, z, C[n]), hits(s, z, C["clip"])
            print(f"CHECK {name}: {len(s)} pairs; {n}", interval(h), "clip", interval(c), "gain", interval([(r, x - y) for (r, x), (_, y) in zip(h, c)]))
