"""The clean test of the judge: 120 pairs, one for each new request, two tries of the untrained model. Page in runs_v2/vote2, key sealed.

    python v2/build_votes2.py runs_v2/vote2.jsonl
"""
import base64
import collections
import hashlib
import io
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_votes import good  # noqa: E402

rng, tries, out = random.Random(8), good(sys.argv[1]), HERE.parent / "runs_v2/vote2"
full = {i: t for i, t in tries.items() if len(t) == 2 and t[0]["png"] != t[1]["png"]}
levels = collections.defaultdict(list)
for i in sorted(full):
    levels[full[i][0]["level"]].append(i)
for ids in levels.values():
    rng.shuffle(ids)
take = []
while len(take) < 120:  # the levels in turn, so that they stay even
    for n in (1, 2, 3, 4):
        if levels[n] and len(take) < 120:
            take.append(levels[n].pop())
    assert any(levels.values()) or len(take) == 120, "too few pairs"
rng.shuffle(take)
shutil.rmtree(out, ignore_errors=True)
(out / "packs").mkdir(parents=True)
page, sealed, pictures = [], {}, {}
for n, i in enumerate(take, 1):
    x, y = rng.sample(full[i], 2)
    names = []
    for z in (x, y):
        name, data = hashlib.sha256(f"{z['png']}{rng.random()}".encode()).hexdigest()[:12], io.BytesIO()
        Image.open(z["png"]).convert("RGB").save(data, "JPEG", quality=90, subsampling=0)
        pictures[name] = base64.b64encode(data.getvalue()).decode()
        names.append(name)
    p = f"q{n:03d}"
    page.append({"id": p, "ask": x["ask"], "L": names[0], "R": names[1]})
    sealed[p] = {"request": i, "thing": x["thing"], "level": x["level"], "again": False, "ask": x["ask"], **{s: {"model": z["model"], "system": z["system"], "k": z["k"], "png": Path(z["png"]).name} for s, z in (("L", x), ("R", y))}}
for n in range(0, len(page), 30):
    (out / f"packs/{n // 30}.json").write_text(json.dumps({q[s]: pictures[q[s]] for q in page[n : n + 30] for s in "LR"}, indent=0))
(out / "pairs.json").write_text("[\n" + ",\n".join(json.dumps(p, ensure_ascii=False) for p in page) + "\n]")
html = (HERE / "vote/index.html").read_text()
assert html.count("KEY='votes-v2'") == 1 and html.count("<title>Which painting is better</title>") == 1
(out / "index.html").write_text(html.replace("KEY='votes-v2'", "KEY='votes-v2-second'").replace("<title>Which painting is better</title>", "<title>Which painting is better, round two</title>"))
(HERE.parent / "results_v2/votes2_key.json").write_text(json.dumps(sealed, indent=0, ensure_ascii=False))
print(len(page), "pairs from", len(full), "full requests; levels", collections.Counter(v["level"] for v in sealed.values()))
