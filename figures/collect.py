"""Boils the published dataset down to the few numbers the figures need -> figures/data.json.
    python figures/collect.py <folder with the dataset> <recogniser scores.json or ->      (only needed to redo the figures)"""
import collections, glob, json, re, statistics as st, sys
from pathlib import Path

root, scores = Path(sys.argv[1]), sys.argv[2]
svg = open(sys.argv[3]).read()  # the blog's rewards.svg: its points are the only source of the held-out curve
points = [(float(a), float(b), c) for a, b, c in re.findall(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="3" fill="(#\w+)"', svg)]
out = {"stage1": {}, "stage2": {}}
for name, colour in (("all", "#3b6fb6"), ("best", "#d07a2d")):
    out["stage1"][name] = [round(0.55 + (162.4 - y) / 755, 3) for x, y, c in points if y < 200 and c == colour]
    out["stage2"][name] = [round(0.4 + (342.8 - y) / 1360, 3) for x, y, c in points if 200 < y < 400 and c == colour]
held = [(round((x - 111.5) / 18.52), round(0.2 + (770 - y) / 272, 4)) for x, y, c in points if y > 600]
out["held"] = {"released": held[0][1], "stage2": held[1][1], "rounds": held[2:]}
out["judge_plotted"] = [[round(2 + (x - 76.9) / 20.9), round((502 - y) / 272, 3)] for x, y, c in points if 400 < y < 600]
rounds, seen = [], set()
rec = json.load(open(scores)) if scores != "-" else {}
for path in sorted(glob.glob(str(root / "stage3/round*.jsonl"))):
    rows = [json.loads(line) for line in open(path)]
    n = rows[0]["round"]
    given = [g for r in rows for g, v in zip(r["meta"]["given"], r["meta"]["verdict"]) if v in ("ok", "ok_lenient")]
    things = {r["thing"] for r in rows}
    mine = [(g, rec[f"r{n:02d}_{i:02d}_{k}"]) for i, r in enumerate(rows) for k, (g, v) in enumerate(zip(r["meta"]["given"], r["meta"]["verdict"])) if f"r{n:02d}_{i:02d}_{k}" in rec]
    rounds.append({"round": n, "mean": round(st.mean(given), 4), "disaster": round(sum(g == -4 for g in given) / len(given), 4), "superb": round(sum(g == 4 for g in given) / len(given), 4),
                   "things": len(things), "new": len(things - seen), "read": round(st.mean(m["read"] for _, m in mine), 4) if mine else None, "read_n": len(mine)})
    seen |= things
out["rounds"] = rounds
for label, wanted in (("votes", lambda n: n == 1), ("judge", lambda n: n > 1)):
    by = collections.defaultdict(list)
    for path in sorted(glob.glob(str(root / "stage3/round*.jsonl"))):
        for i, line in enumerate(open(path)):
            r = json.loads(line)
            if wanted(r["round"]):
                for k, g in enumerate(r["meta"]["given"]):
                    m = rec.get(f"r{r['round']:02d}_{i:02d}_{k}")
                    if m:
                        by[g].append(m["read"])
    out[f"read_by_{label}"] = [[g, round(st.mean(v), 4), len(v)] for g, v in sorted(by.items())]
g = json.loads(open(root / "stage3/round05.jsonl").readline())
out["group"] = {"ask": g["prompt"][1]["content"], "programs": g["completions"], "rewards": g["rewards"], "trained": [round(a, 3) for a in g["advantages"]]}
json.dump(out, open(Path(__file__).parent / "data.json", "w"), indent=1)
