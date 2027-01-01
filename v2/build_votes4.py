"""The owner's blind vote on the long run: updates 50, 75, 100 and 150 against each other on the 40 dev requests. Page in runs_v2/vote4, key sealed.

    python v2/build_votes4.py --paint LONG     paints what is needed (LONG = the run's results folder), resumes
    python v2/build_votes4.py LONG             builds the page; then python v2/taste.py seals its guesses, before any vote
    python v2/build_votes4.py --read VOTES.json
Every request gives each of the six pairings one pair, 240 in all. Each update meets each other one with a different try, so no painting
is shown twice as long as all its tries painted; nothing is picked by looks or scores.
Rule fixed before any vote: an update's score is its share of wins (tie = half) over its 120 pairs. One update is better than another only
if the interval of the difference of their scores, resampled over requests, lies clear of zero. The best score is the one to use; where it
is not clear of the next, they count as tied. The taste model (learned from the owner's first three rounds only) passes if it names the
winner in at least 65% of the decided pairs with a range clear of 50%.
"""
import base64
import hashlib
import io
import itertools
import json
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import asks  # noqa: E402

ROOT = HERE.parent
UPDATES, BOOK, KEY = (50, 75, 100, 150), ROOT / "runs_v2/check/painted.json", ROOT / "results_v2/votes4_key.json"


def paint_all(folder):
    import paint

    have = json.loads(BOOK.read_text()) if BOOK.exists() else {}
    jobs = [(f"{u}|{r['id']}|{r['k']}", r["reply"]) for u in UPDATES for r in map(json.loads, open(Path(folder) / f"dev-u{u}.jsonl"))]
    jobs = [j for j in jobs if j[0] not in have]
    painter = paint.Painter(ROOT / "runs_v2/png", lanes=4)
    with ThreadPoolExecutor(4) as pool:
        for n, (key, g) in enumerate(pool.map(lambda j: (j[0], painter.paint(j[1])), jobs), 1):
            if not g.infra:
                have[key] = {"ok": g.ok, "png": str(g.png) if g.ok else None, "infra": False}
            if n % 20 == 0:
                BOOK.write_text(json.dumps(have))
                print(n, "of", len(jobs), flush=True)
    BOOK.write_text(json.dumps(have))
    painter.close()
    print("painted", {u: sum(v["ok"] for k, v in have.items() if k.startswith(f"{u}|")) for u in UPDATES}, "of 160 each")


def build(folder):
    rng, out, have = random.Random(10), ROOT / "runs_v2/vote4", json.loads(BOOK.read_text())
    ask = {r["id"]: r["ask"] for r in asks.load("dev")}
    assert all(f"{u}|{i}|{k}" in have for u in UPDATES for i in ask for k in range(4)), "not everything is painted yet"
    pairs = []
    for i in sorted(ask):
        good = {u: rng.sample(x, len(x)) for u in UPDATES if (x := [(k, have[f"{u}|{i}|{k}"]["png"]) for k in range(4) if have[f"{u}|{i}|{k}"]["ok"]])}
        turn = dict.fromkeys(UPDATES, 0)
        for a, b in rng.sample(list(itertools.combinations(UPDATES, 2)), 6):
            two = []
            for u in (a, b):
                k, png = good[u][turn[u] % len(good[u])]
                turn[u] += 1
                two.append({"update": u, "k": k, "png": Path(png).name})
            pairs.append((i, rng.sample(two, 2)))
    rng.shuffle(pairs)
    shutil.rmtree(out, ignore_errors=True)
    (out / "packs").mkdir(parents=True)
    page, sealed, pictures = [], {}, {}
    for n, (i, two) in enumerate(pairs, 1):
        names = []
        for z in two:
            name, data = hashlib.sha256(f"{z['png']}{rng.random()}".encode()).hexdigest()[:12], io.BytesIO()
            Image.open(ROOT / "runs_v2/png" / z["png"]).convert("RGB").save(data, "JPEG", quality=90, subsampling=0)
            pictures[name] = base64.b64encode(data.getvalue()).decode()
            names.append(name)
        p = f"q{n:03d}"
        page.append({"id": p, "ask": ask[i], "L": names[0], "R": names[1]})
        sealed[p] = {"request": i, "ask": ask[i], "L": two[0], "R": two[1]}
    for n in range(0, len(page), 30):
        (out / f"packs/{n // 30}.json").write_text(json.dumps({q[s]: pictures[q[s]] for q in page[n : n + 30] for s in "LR"}, indent=0))
    (out / "pairs.json").write_text("[\n" + ",\n".join(json.dumps(p, ensure_ascii=False) for p in page) + "\n]")
    html = (HERE / "vote/index.html").read_text()
    assert html.count("KEY='votes-v2'") == 1 and html.count("<title>Which painting is better</title>") == 1
    (out / "index.html").write_text(html.replace("KEY='votes-v2'", "KEY='votes-v2-fourth'").replace("<title>Which painting is better</title>", "<title>Which painting is better, round four</title>"))
    KEY.write_text(json.dumps(sealed, indent=0, ensure_ascii=False))
    shown = [z["png"] for v in sealed.values() for z in (v["L"], v["R"])]
    print(len(page), "pairs; paintings shown", len(shown), "different", len(set(shown)), "; left", {u: sum(v["L"]["update"] == u for v in sealed.values()) for u in UPDATES})


def read(file):
    import agree

    votes, key = json.load(open(file)), json.load(open(KEY))
    won = {p: {"L": 1.0, "R": 0.0, "=": 0.5}[votes[p]["v"] if isinstance(votes[p], dict) else votes[p]] for p in key if p in votes}
    print(len(won), "of", len(key), "votes; ties", sum(w == 0.5 for w in won.values()))
    score = {u: [(key[p]["request"], w if key[p]["L"]["update"] == u else 1 - w) for p, w in won.items() if u in (key[p]["L"]["update"], key[p]["R"]["update"])] for u in UPDATES}
    for u in UPDATES:
        print(f"update {u}: share of wins {agree.interval(score[u])} on {len(score[u])}")
    for a, b in itertools.combinations(UPDATES, 2):
        rows = [(key[p]["request"], w if key[p]["L"]["update"] == a else 1 - w) for p, w in won.items() if {key[p]["L"]["update"], key[p]["R"]["update"]} == {a, b}]
        ids, rng, by = sorted({r for r, _ in score[a]}), random.Random(0), {u: {} for u in (a, b)}
        for u in (a, b):
            for r, w in score[u]:
                by[u].setdefault(r, []).append(w)
        mean = lambda u, pick: sum(sum(by[u].get(r, [])) for r in pick) / sum(len(by[u].get(r, [])) for r in pick)  # noqa: E731
        d = sorted(mean(a, c) - mean(b, c) for c in (rng.choices(ids, k=len(ids)) for _ in range(4000)))
        print(f"{a} - {b}: difference of scores {mean(a, ids) - mean(b, ids):+.3f} ({d[100]:+.3f} to {d[3899]:+.3f}); direct pairs, {a} wins {agree.interval(rows)} of {len(rows)}")


if __name__ == "__main__":
    {"--paint": lambda: paint_all(sys.argv[2]), "--read": lambda: read(sys.argv[2])}.get(sys.argv[1], lambda: build(sys.argv[1]))()
