"""Chooses the pairs and writes the voting page's folder (runs_v2/vote) and the sealed key (results_v2/votes_key.json).

    python v2/build_votes.py INKLING.jsonl OPPONENTS.jsonl
The page holds only opaque names; which model painted what stands in the key alone.
190 pairs of two tries of the untrained model, 90 of it against an open model, 20 shown again swapped (how steady is the voter?).
"""
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render_all import key  # noqa: E402


def good(file):
    done = json.loads(Path(file.replace(".jsonl", ".painted.json")).read_text())
    out = {}
    for r in map(json.loads, open(file)):
        p = done.get(key(r))
        if p and p["ok"]:
            out.setdefault(r["id"], []).append({**{k: r.get(k) for k in ("id", "thing", "level", "ask", "k")}, "model": r.get("model", "inkling-2-small"), "png": p["png"]})
    return out


def main(ours, theirs, own=190, open_=90, again=20, seed=7):
    rng, a, b = random.Random(seed), good(ours), good(theirs)
    pairs = []
    for i in sorted(b):
        if a.get(i):
            pairs += [(rng.choice(a[i]), x) for x in b[i]]
    rng.shuffle(pairs)
    pairs = pairs[:open_]
    used, pool = set(), []
    for i in sorted(a):
        tries = rng.sample(a[i], len(a[i]))
        for n, (x, y) in enumerate([(tries[m], tries[m + 1]) for m in range(0, len(tries) - 1, 2)]):  # each picture once first
            pool.append((n, rng.random(), x, y))
    pool.sort(key=lambda t: t[:2])
    pairs += [(x, y) for _, _, x, y in pool[: own + open_ - len(pairs)]]
    rng.shuffle(pairs)
    pairs = [(x, y) if rng.random() < 0.5 else (y, x) for x, y in pairs]
    first = pairs[: len(pairs) * 2 // 3]
    pairs += [(y, x) for x, y in rng.sample(first, again)]
    n0 = len(pairs) - again
    order = list(range(n0 - 60, len(pairs)))
    rng.shuffle(order)
    order = list(range(n0 - 60)) + order
    page, sealed = [], {}
    out = HERE.parent / "runs_v2/vote"
    shutil.rmtree(out, ignore_errors=True)
    (out / "img").mkdir(parents=True)
    names = {}
    for spot, j in enumerate(order):
        x, y = pairs[j]
        for z in (x, y):
            if z["png"] not in names:
                names[z["png"]] = hashlib.sha256(f"{seed}{z['png']}salt{rng.random()}".encode()).hexdigest()[:12]
                Image.open(z["png"]).convert("RGB").save(out / "img" / (names[z["png"]] + ".jpg"), quality=90, subsampling=0)
        p = f"p{spot + 1:03d}"
        page.append({"id": p, "ask": x["ask"], "L": names[x["png"]], "R": names[y["png"]]})
        same = lambda u, v: {u["png"], v["png"]} == {x["png"], y["png"]}  # noqa: E731
        sealed[p] = {"request": x["id"], "thing": x["thing"], "level": x["level"], "again": j >= n0, "ask": x["ask"], **{s: {"model": z["model"], "k": z["k"], "png": Path(z["png"]).name} for s, z in (("L", x), ("R", y))}}
        assert same(x, y) and x["id"] == y["id"]
    (out / "pairs.json").write_text("[\n" + ",\n".join(json.dumps(p, ensure_ascii=False) for p in page) + "\n]")
    shutil.copy(HERE / "vote/index.html", out / "index.html")
    (HERE.parent / "results_v2/votes_key.json").write_text(json.dumps(sealed, indent=0, ensure_ascii=False))
    import collections

    print(len(page), "pairs,", len(names), "pictures;", collections.Counter(tuple(sorted({v["L"]["model"], v["R"]["model"]})) for v in sealed.values()), "levels", collections.Counter(v["level"] for v in sealed.values()))


if __name__ == "__main__":
    main(*sys.argv[1:])
