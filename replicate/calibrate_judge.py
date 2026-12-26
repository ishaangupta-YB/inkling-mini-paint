"""Before you pay a judge for a whole run: does it agree with a human? Tested on the blog team's 640 published votes.

    python replicate/calibrate_judge.py --recogniser openai/clip-vit-base-patch16         # free, local
    python replicate/calibrate_judge.py --judge accounts/fireworks/models/kimi-k3p1-pro --groups 20 --pay    # billed

The number to read: of all pairs of tries at the SAME request that the human scored differently, how often does the
judge put the same one first? 0.50 is a coin. The recognisers reach 0.61 to 0.65 (guide 04). A judge that is not
clearly above that adds cost and no taste.
"""
import argparse
import asyncio
import itertools
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wcfw  # noqa: E402
from wcfw import task  # noqa: E402
from wcfw.reward import GroupJudge, Recogniser, openai_judge, paint, painters  # noqa: E402

VOTES = "https://huggingface.co/datasets/xikron/inkling-2-small-multimedia-data/resolve/9a257bec93d4db5d71c2e16a100478dc84193099/stage3/round01.jsonl"


def agreement(votes, scores):
    """(pairs in the human's order, pairs compared); a tie by the judge counts half."""
    right = total = 0
    for a, b in itertools.combinations(range(len(votes)), 2):
        if votes[a] != votes[b] and scores[a] is not None and scores[b] is not None:
            total += 1
            right += 0.5 if scores[a] == scores[b] else float((votes[a] > votes[b]) == (scores[a] > scores[b]))
    return right, total


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judge")
    p.add_argument("--recogniser")
    p.add_argument("--pay", action="store_true", help="yes, I accept that the judge is billed")
    p.add_argument("--groups", type=int, default=80)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    if bool(args.judge) == bool(args.recogniser):
        p.error("give either --judge or --recogniser")
    if args.judge and not args.pay:
        p.error("--judge calls a paid model: add --pay if you want that")
    path = wcfw.ROOT / "runs/round01.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(VOTES, path)
    groups = [json.loads(line) for line in open(path)][: args.groups]
    with painters(args.workers) as pool:
        tries = list(pool.map(paint, [c for g in groups for c in g["completions"]], chunksize=4))
    painted = [tries[i * 8 : i * 8 + 8] for i in range(len(groups))]
    right = total = 0
    if args.recogniser:
        recogniser = Recogniser(args.recogniser, task.labels()[0])
        scores = []
        for g, row in zip(groups, painted):
            reads = iter(recogniser.score([x.image() for x in row if x.ok], [g["thing"]] * sum(x.ok for x in row)))
            scores.append([next(reads)["margin"] if x.ok else None for x in row])
    else:
        judge = GroupJudge(openai_judge(args.judge), 8)

        async def all_groups():
            gate = asyncio.Semaphore(4)

            async def one(i):
                async with gate:
                    ask = groups[i]["prompt"][1]["content"]
                    return await asyncio.gather(*(judge.rank(i, k, ask, x.png if x.ok else None) for k, x in enumerate(painted[i])))

            return await asyncio.gather(*(one(i) for i in range(len(groups))))

        scores = asyncio.run(all_groups())
    for g, row in zip(groups, scores):
        r, t = agreement(g["meta"]["given"], row)
        right, total = right + r, total + t
    print(f"{args.judge or args.recogniser}: agrees with the human on {right / max(1, total):.3f} of {total} pairs ({len(groups)} requests)")
    return right / max(1, total), total


if __name__ == "__main__":
    main()
