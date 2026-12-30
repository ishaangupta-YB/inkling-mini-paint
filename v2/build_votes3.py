"""The owner's blind vote after the rehearsal: the untrained model against each run on the 40 dev requests. Page in runs_v2/vote3, key sealed.

    python v2/build_votes3.py runs_v2/lr5e-5 runs_v2/lr1e-4
    python v2/build_votes3.py --read VOTES.json      the result; VOTES.json = {pair: {v: L, R or =}}
For each request and run, the first two tries of the run that painted meet untrained tries (the runs meet different ones). Nothing is
picked by looks or scores. Rule fixed before any vote: a run is better if its share (tie = half) has an interval, resampled over
requests, wholly above 50%.
"""
import base64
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
import agree  # noqa: E402
import asks  # noqa: E402
import before_after  # noqa: E402

KEY = HERE.parent / "results_v2/votes3_key.json"


def read(file):
    votes, key = json.load(open(file)), json.load(open(KEY))
    for run in sorted({v["run"] for v in key.values()}):
        rows = [(v["request"], 0.5 if votes[p]["v"] == "=" else float(v[votes[p]["v"]]["model"] != "untrained")) for p, v in key.items() if v["run"] == run and p in votes]
        print(f"{run}: owner prefers trained over untrained {agree.interval(rows)} on {len(rows)} pairs; ties {sum(x == 0.5 for _, x in rows)}")


def main(folders):
    rng, out = random.Random(9), HERE.parent / "runs_v2/vote3"
    base, ask = before_after.load(before_after.RUNS / "base-dev"), {r["id"]: r["ask"] for r in asks.load("dev")}
    good = lambda tries, i: [(k, v["png"]) for (r, k), (v, _) in sorted(tries.items()) if r == i and v["ok"]]  # noqa: E731
    pairs = []
    for i in ask:
        old = good(base, i)
        for n, f in enumerate(folders):
            for x, y in zip(good(before_after.load(Path(f) / "dev"), i)[:2], old[2 * n : 2 * n + 2]):
                pairs.append((i, Path(f).name, {"model": Path(f).name, "k": x[0], "png": x[1]}, {"model": "untrained", "k": y[0], "png": y[1]}))
    rng.shuffle(pairs)
    shutil.rmtree(out, ignore_errors=True)
    (out / "packs").mkdir(parents=True)
    page, sealed, pictures = [], {}, {}
    for n, (i, run, *two) in enumerate(pairs, 1):
        rng.shuffle(two)
        names = []
        for z in two:
            name, data = hashlib.sha256(f"{z['png']}{rng.random()}".encode()).hexdigest()[:12], io.BytesIO()
            Image.open(z["png"]).convert("RGB").save(data, "JPEG", quality=90, subsampling=0)
            pictures[name] = base64.b64encode(data.getvalue()).decode()
            names.append(name)
        p = f"q{n:03d}"
        page.append({"id": p, "ask": ask[i], "L": names[0], "R": names[1]})
        sealed[p] = {"request": i, "run": run, "ask": ask[i], **{s: {**z, "png": Path(z["png"]).name} for s, z in zip("LR", two)}}
    for n in range(0, len(page), 30):
        (out / f"packs/{n // 30}.json").write_text(json.dumps({q[s]: pictures[q[s]] for q in page[n : n + 30] for s in "LR"}, indent=0))
    (out / "pairs.json").write_text("[\n" + ",\n".join(json.dumps(p, ensure_ascii=False) for p in page) + "\n]")
    html = (HERE / "vote/index.html").read_text()
    assert html.count("KEY='votes-v2'") == 1 and html.count("<title>Which painting is better</title>") == 1
    (out / "index.html").write_text(html.replace("KEY='votes-v2'", "KEY='votes-v2-third'").replace("<title>Which painting is better</title>", "<title>Which painting is better, round three</title>"))
    KEY.write_text(json.dumps(sealed, indent=0, ensure_ascii=False))
    print(len(page), "pairs;", {Path(f).name: sum(v["run"] == Path(f).name for v in sealed.values()) for f in folders}, "trained on the left", sum(v["L"]["model"] != "untrained" for v in sealed.values()))


if __name__ == "__main__":
    read(sys.argv[2]) if sys.argv[1] == "--read" else main(sys.argv[1:])
