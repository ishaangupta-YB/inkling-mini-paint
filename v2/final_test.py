"""The final test, by results_v2/FINAL_TEST_PLAN.md.

    python v2/final_test.py --judge     model judges, writes results_v2/final/judges.json, resumes
    python v2/final_test.py --names     SigLIP2-base names the subject (local)
    python v2/final_test.py --vote      builds the owner's blind page in runs_v2/vote5, key sealed
    python v2/final_test.py --read VOTES.json
Needs runs_v2/final/{ours,untrained,kimi,minimax}.{jsonl,painted.json}.
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agree  # noqa: E402
import asks  # noqa: E402

ROOT = HERE.parent
RUN, OUT = ROOT / "runs_v2/final", ROOT / "results_v2/final"
WHO = {"untrained": (100, 4, 80), "kimi": (60, 1, 60), "minimax": (40, 1, 40)}  # requests, tries, pairs in the vote
JUDGES = {"glm": "glm-5p3-flash", "kimi": "kimi-k3p1-pro", "ds": "deepseek-v4p1-flash-1214"}
ask = {r["id"]: r for r in asks.load("test")}
ids = sorted(ask)


def load(who):
    """{(request, try): picture or None}; a try without a painting is None."""
    return {(k.split("|")[3], int(k.split("|")[4])): v["png"] if v["ok"] else None for k, v in json.load(open(RUN / f"{who}.painted.json")).items()}


def judge():
    import nexus
    import pair_judge

    OUT.mkdir(exist_ok=True)
    file, ours = OUT / "judges.json", load("ours")
    done = json.loads(file.read_text()) if file.exists() else {}
    jobs, other = [], {w: load(w) for w in WHO}
    for w, (n, tries, _) in WHO.items():
        for i in ids[:n]:
            for k in range(tries):
                for j in JUDGES:
                    for t in (0, 1):
                        if j != w and ours.get((i, k)) and other[w].get((i, k)) and f"{w}|{i}|{k}|{j}|{t}" not in done:
                            jobs.append((w, i, k, j, t))

    def one(job):
        w, i, k, j, t = job
        pair = [Path(ours[i, k]).name, Path(other[w][i, k]).name]
        got = pair_judge.prob_a(JUDGES[j], pair_judge.show(ask[i]["ask"], *(pair[::-1] if t else pair)))
        return None if got is None else 1 - got if t else got

    with ThreadPoolExecutor(12) as pool:
        for n, (job, got) in enumerate(zip(jobs, pool.map(one, jobs)), 1):
            if got is not None:
                done["|".join(map(str, job))] = round(got, 4)
            if n % 50 == 0 or n == len(jobs):
                file.write_text(json.dumps(done, indent=0))
                print(n, "of", len(jobs), flush=True)
    for w, (n, tries, _) in WHO.items():
        for j in JUDGES:
            if j == w:
                continue
            both, every, unread = [], [], 0
            for i in ids[:n]:
                for k in range(tries):
                    a, b = bool(ours.get((i, k))), bool(other[w].get((i, k)))
                    if a and b:
                        x = [done.get(f"{w}|{i}|{k}|{j}|{t}") for t in (0, 1)]
                        if None in x:
                            unread += 1
                            continue
                        both.append((i, 1.0 if sum(x) > 1 else 0.5 if sum(x) == 1 else 0.0))
                        every.append(both[-1])
                    else:
                        every.append((i, 0.5 + 0.5 * (a - b)))
            print(f"against {w:9} by {j:4}: ours preferred, painted pairs {agree.interval(both)} of {len(both)}; failures counted {agree.interval(every)} of {len(every)}; unread {unread}")
    print(f"Nexus this month ${nexus.total():.2f}")


def names():
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    torch.set_num_threads(4)
    s = json.load(open(HERE / "data/splits.json"))
    labels = sorted({t for x in ("train", "dev", "test", "bridge") for t in s[x]})
    name = "google/siglip2-base-patch16-224"
    model, proc = AutoModel.from_pretrained(name).eval(), AutoProcessor.from_pretrained(name)
    unit = lambda x: torch.nn.functional.normalize(getattr(x, "pooler_output", x), dim=-1)  # noqa: E731
    with torch.inference_mode():
        text = torch.cat([unit(model.get_text_features(**proc(text=[f"a watercolor painting of a {t}" for t in labels[n : n + 64]], padding="max_length", max_length=64, return_tensors="pt"))) for n in range(0, len(labels), 64)])
        got = {}
        for who in ("ours", "untrained"):
            tries = load(who)
            keys = [k for k, v in tries.items() if v]
            hit = {k: 0.0 for k in tries}
            for n in range(0, len(keys), 16):
                e = unit(model.get_image_features(**proc(images=[Image.open(tries[k]).convert("RGB") for k in keys[n : n + 16]], return_tensors="pt")))
                for k, best in zip(keys[n : n + 16], (e @ text.T).argmax(-1).tolist()):
                    hit[k] = float(labels[best] == ask[k[0]]["thing"])
            got[who] = hit
            print(who, "named right, no painting = wrong:", agree.interval([(i, x) for (i, _), x in hit.items()]), "of", len(hit), flush=True)
    print("gain", agree.interval([(k[0], got["ours"][k] - got["untrained"][k]) for k in got["ours"] if k in got["untrained"]]))
    OUT.mkdir(exist_ok=True)
    (OUT / "names.json").write_text(json.dumps({w: {f"{i}|{k}": x for (i, k), x in h.items()} for w, h in got.items()}, indent=0))


def vote():
    import base64
    import hashlib
    import io
    import shutil

    from PIL import Image

    rng, out, ours, pairs = random.Random(11), ROOT / "runs_v2/vote5", load("ours"), []
    for w, (n, _, most) in WHO.items():
        other = load(w)
        both = [i for i in ids[:n] if ours.get((i, 0)) and other.get((i, 0))]
        for i in rng.sample(both, min(most, len(both))):
            pairs.append((i, w, rng.sample([("ours", ours[i, 0]), (w, other[i, 0])], 2)))
    rng.shuffle(pairs)
    shutil.rmtree(out, ignore_errors=True)
    (out / "packs").mkdir(parents=True)
    page, sealed, pictures = [], {}, {}
    for n, (i, w, two) in enumerate(pairs, 1):
        names = []
        for _, png in two:
            name, data = hashlib.sha256(f"{png}{rng.random()}".encode()).hexdigest()[:12], io.BytesIO()
            Image.open(png).convert("RGB").save(data, "JPEG", quality=90, subsampling=0)
            pictures[name] = base64.b64encode(data.getvalue()).decode()
            names.append(name)
        page.append({"id": f"q{n:03d}", "ask": ask[i]["ask"], "L": names[0], "R": names[1]})
        sealed[f"q{n:03d}"] = {"request": i, "ask": ask[i]["ask"], "against": w, **{s: {"who": x, "png": Path(png).name} for s, (x, png) in zip("LR", two)}}
    for n in range(0, len(page), 30):
        (out / f"packs/{n // 30}.json").write_text(json.dumps({q[s]: pictures[q[s]] for q in page[n : n + 30] for s in "LR"}, indent=0))
    (out / "pairs.json").write_text("[\n" + ",\n".join(json.dumps(p, ensure_ascii=False) for p in page) + "\n]")
    html = (HERE / "vote/index.html").read_text()
    assert html.count("KEY='votes-v2'") == 1 and html.count("<title>Which painting is better</title>") == 1
    (out / "index.html").write_text(html.replace("KEY='votes-v2'", "KEY='votes-v2-final'").replace("<title>Which painting is better</title>", "<title>Which painting is better, the final test</title>"))
    OUT.mkdir(exist_ok=True)
    (OUT / "votes_key.json").write_text(json.dumps(sealed, indent=0, ensure_ascii=False))
    print(len(page), "pairs", {w: sum(p[1] == w for p in pairs) for w in WHO}, "; ours on the left", sum(v["L"]["who"] == "ours" for v in sealed.values()))


def read(file):
    votes, key = json.load(open(file)), json.load(open(OUT / "votes_key.json"))
    for w in WHO:
        rows = [(q["request"], 0.5 if votes[p]["v"] == "=" else float(q[votes[p]["v"]]["who"] == "ours")) for p, q in key.items() if q["against"] == w and p in votes]
        if rows:
            m, low, high = agree.interval(rows)
            print(f"owner, ours against {w}: {m:.3f} ({low:.3f} to {high:.3f}) of {len(rows)}, ties {sum(x == 0.5 for _, x in rows)}:", "preferred" if low > 0.5 else "behind" if high < 0.5 else "not decided")


if __name__ == "__main__":
    {"--judge": judge, "--names": names, "--vote": vote, "--read": lambda: read(sys.argv[2])}[sys.argv[1]]()
