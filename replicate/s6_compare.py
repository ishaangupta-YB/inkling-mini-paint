"""Step 6: is B really better than A? Paired by thing, with an honest error bar.

    python replicate/s6_compare.py runs/base-test.jsonl runs/rl-test.jsonl

The 8 tries of one thing are alike, so 272 paintings are NOT 272 independent facts: the things are. The interval comes
from drawing things, not paintings, again and again (a bootstrap over things).
"""
import collections
import json
import sys

import numpy as np


def by_thing(path, key="read"):
    out = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        out[r["thing"]].append(float(r[key]))
    return out


def compare(a, b, draws=10_000, seed=0):
    things = sorted(set(a) & set(b))
    if not things:
        raise SystemExit("the two files share no thing")
    pa, pb = np.array([np.mean(a[t]) for t in things]), np.array([np.mean(b[t]) for t in things])
    pick = np.random.default_rng(seed).integers(0, len(things), (draws, len(things)))
    span = lambda x: [float(v) for v in np.percentile(x[pick].mean(1), [2.5, 97.5])]  # noqa: E731
    return {"things": len(things), "a": float(pa.mean()), "a_95": span(pa), "b": float(pb.mean()), "b_95": span(pb), "gain": float((pb - pa).mean()), "gain_95": span(pb - pa)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    r = compare(by_thing(sys.argv[1]), by_thing(sys.argv[2]))
    print(f"{r['things']} things\nA    {r['a']:.3f}  (95%: {r['a_95'][0]:.3f} to {r['a_95'][1]:.3f})\nB    {r['b']:.3f}  (95%: {r['b_95'][0]:.3f} to {r['b_95'][1]:.3f})")
    print(f"B-A  {r['gain']:+.3f}  (95%: {r['gain_95'][0]:+.3f} to {r['gain_95'][1]:+.3f})  " + ("a real difference" if r["gain_95"][0] > 0 or r["gain_95"][1] < 0 else "could still be luck: no conclusion"))
