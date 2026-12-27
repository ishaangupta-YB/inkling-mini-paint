"""Step 3 again, for later rounds: pick each request's best tries with several eyes, not only the reward's.

    python replicate/s3b_pick.py runs/rl/tries.jsonl --out replicate/data/sft2.jsonl

The blog's jump from 23% to 53% came before its RL, from rounds of "paint many, learn from your own best". Here the best are
found in two steps. The reward's recogniser (CLIP B/16) proposes up to --propose tries of a request. They are painted
again and judged by B/16 and L/14 together (a try that fools one rarely fools both) plus a little of the LAION beauty
score. On the published votes this blend agreed with people on 64% of pairs, recognition alone on 61% (results/TASTE_CHECK.md).
SigLIP2, the examiner, takes no part. Everything runs here; nothing is asked of Fireworks.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402

from wcfw import task  # noqa: E402
from wcfw.reward import REWARD_MODEL, Recogniser, paint, painters  # noqa: E402

LARGE = "openai/clip-vit-large-patch14"
BEAUTY = ("shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE", "684098de3856fa4678bf800efc05635de5b6cde5")


def beauty_head():
    """The LAION "improved aesthetic predictor": a small network on CLIP L/14's picture features. Weights only, no foreign code."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    kept = {k[7:]: v for k, v in load_file(hf_hub_download(BEAUTY[0], "model.safetensors", revision=BEAUTY[1])).items() if k.startswith("layers.")}
    skip = torch.nn.Identity
    net = torch.nn.Sequential(torch.nn.Linear(768, 1024), skip(), torch.nn.Linear(1024, 128), skip(), torch.nn.Linear(128, 64), skip(), torch.nn.Linear(64, 16), torch.nn.Linear(16, 1))
    net.load_state_dict(kept)
    return net.eval()


def propose(records, count, floor):
    """The `count` best different replies of every training request, by the reward they had."""
    by_ask, held = collections.defaultdict(dict), {t for s in ("dev", "test", "wide") for t in task.things(s)}
    for r in records:
        if r.get("evaluation") or r.get("split", "train") != "train":
            continue
        assert r["thing"] not in held, r["thing"]
        if r["painted"] and r["recognised"] >= floor:
            by_ask[(r["thing"], r["ask"])][r["reply"]] = r
    return [r for tries in by_ask.values() for r in sorted(tries.values(), key=lambda r: -r["reward"])[:count]]


def pick(found, keep, floor, weight):
    """found: dicts with thing, ask, program, seen (mean of both recognisers, 0..1), beauty. -> the rows to learn from."""
    spread = lambda key: float(np.std([f[key] for f in found])) or 1.0  # noqa: E731
    seen, beauty, by_ask = spread("seen"), spread("beauty"), collections.defaultdict(list)
    for f in found:
        if f["seen"] >= floor:
            by_ask[(f["thing"], f["ask"])].append(f)
    for (thing, ask), tries in sorted(by_ask.items()):
        used = set()
        for f in sorted(tries, key=lambda f: -(f["seen"] / seen + weight * f["beauty"] / beauty)):
            if f["program"] not in used and len(used) < keep:
                used.add(f["program"])
                yield {**f, "messages": [*task.row(thing, ask, "train")["messages"], {"role": "assistant", "content": f["program"]}]}


def main(argv=None):
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tries", nargs="+")
    p.add_argument("--propose", type=int, default=4)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--floor", type=float, default=0.3)
    p.add_argument("--beauty", type=float, default=0.5, help="weight of the beauty score against recognition, both in spreads")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    chosen = propose([json.loads(line) for path in args.tries for line in open(path)], args.propose, 0.15)
    print(f"{len(chosen)} tries proposed", flush=True)
    with painters(args.workers) as pool:
        painted = list(pool.map(paint, [r["reply"] for r in chosen], chunksize=8))
    both = [(r, x) for r, x in zip(chosen, painted) if x.ok and not x.slips]
    large, head, found = Recogniser(LARGE, task.labels()[1]), beauty_head(), []
    assert REWARD_MODEL != LARGE
    from PIL import ImageOps

    for start in range(0, len(both), 16):
        part = both[start : start + 16]
        pictures = [x.image() for _, x in part]
        with torch.no_grad():
            features = [large._unit(large.model.get_image_features(**large.proc(images=ps, return_tensors="pt"))) for ps in (pictures, [ImageOps.mirror(q) for q in pictures])]
            beauty = head(features[0]).squeeze(1).tolist()
        straight, mirrored = ((100 * f @ large.text.T).numpy() for f in features)
        for i, (r, x) in enumerate(part):
            s = large._one(straight[i], mirrored[i], [large.index[n] for n in large.names(r["thing"])])
            found.append({"thing": r["thing"], "ask": r["ask"], "program": x.program, "small": r["recognised"], "large": s["recognised"], "read_by_both": int(r["read"] and s["read"]), "seen": (r["recognised"] + s["recognised"]) / 2, "beauty": beauty[i]})
        if start % 320 == 0:
            print(f"  {start + len(part)} of {len(both)} judged", flush=True)
    rows = list(pick(found, args.keep, args.floor, args.beauty))
    Path(args.out).write_text("".join(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in rows))
    Path(args.out).with_suffix(".judged.json").write_text(json.dumps(found))
    mean = lambda rs, k: round(float(np.mean([r[k] for r in rs])), 3)  # noqa: E731
    result = {"examples": len(rows), "requests": len({r["ask"] for r in rows}), "things": len({r["thing"] for r in rows}), **{k: [mean(found, k), mean(rows, k)] for k in ("seen", "read_by_both", "beauty")}}
    print(json.dumps(result), "-> proposed and picked averages in brackets", flush=True)
    return result


if __name__ == "__main__":
    main()
