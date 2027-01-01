"""A small model of the owner's taste: ridge on the difference of two paintings' CLIP-L embeddings. Free and local; it does not see the request.

    python v2/taste.py                     learns from voting rounds 1 to 3, writes its guesses for round 4 to results_v2/votes4_guess.json
    python v2/taste.py --check VOTES.json  how often the sealed guesses name the owner's choice
Strength of the ridge (300) fixed on 1 January 2027, before round 4 existed.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT, PNG = HERE.parent, HERE.parent / "runs_v2/png"
R, STORE, GUESS = ROOT / "results_v2", ROOT / "runs_v2/check/emb.pt", ROOT / "results_v2/votes4_guess.json"
ROUNDS = ((R / "votes.json", "votes_key"), (R / "votes2.json", "votes2_key"), (R / "check_1jan/votes3.json", "votes3_key"))
val = lambda x: x if isinstance(x, str) or x is None else x.get("v")  # noqa: E731


def embed(names):
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel

    have = torch.load(STORE) if STORE.exists() else {}
    want = [n for n in dict.fromkeys(names) if str(PNG / n) not in have]
    if want:
        torch.set_num_threads(4)
        name, began = "openai/clip-vit-large-patch14", time.time()
        model, proc = CLIPModel.from_pretrained(name).eval(), CLIPImageProcessor.from_pretrained(name)
        with torch.inference_mode():
            for i in range(0, len(want), 8):
                x = model.get_image_features(**proc(images=[Image.open(PNG / n).convert("RGB") for n in want[i : i + 8]], return_tensors="pt"))
                for n, y in zip(want[i : i + 8], torch.nn.functional.normalize(getattr(x, "pooler_output", x), dim=-1)):
                    have[str(PNG / n)] = y.clone()
                if i % 80 == 0:
                    torch.save(have, STORE)
                    print(i, "of", len(want), round(time.time() - began), "s", flush=True)
        torch.save(have, STORE)
    return {n: have[str(PNG / n)].numpy() * 10 for n in names}


def main():
    won, lost = [], []
    for votes, key in ROUNDS:
        v = json.load(open(votes))
        for p, q in json.load(open(R / f"{key}.json")).items():
            x = val(v.get(p))
            if x in ("L", "R") and not q.get("again"):
                won.append(os.path.basename(q[x]["png"]))
                lost.append(os.path.basename(q["R" if x == "L" else "L"]["png"]))
    key4 = json.load(open(R / "votes4_key.json"))
    e = embed(won + lost + [q[s]["png"] for q in key4.values() for s in "LR"])
    x = np.array([e[a] - e[b] for a, b in zip(won, lost)])
    w = x.T @ np.linalg.solve(x @ x.T + 300 * np.eye(len(x)), np.ones(len(x)))
    GUESS.write_text(json.dumps({p: round(float((e[q["L"]["png"]] - e[q["R"]["png"]]) @ w), 5) for p, q in key4.items()}, indent=0))
    print("learned from", len(x), "votes; guesses sealed for", len(key4), "pairs; says left in", sum(g > 0 for g in json.loads(GUESS.read_text()).values()))


def check(file):
    import agree

    v, key, guess = json.load(open(file)), json.load(open(R / "votes4_key.json")), json.load(open(GUESS))
    rows = [(key[p]["request"], float((guess[p] > 0) == (val(v[p]) == "L"))) for p in key if val(v.get(p)) in ("L", "R")]
    print("taste model names the owner's choice:", agree.interval(rows), "of", len(rows))


if __name__ == "__main__":
    check(sys.argv[2]) if sys.argv[1:2] == ["--check"] else main()
