"""Step 3: keep the best tries as SFT examples ("best of N"): the model learns from its own lucky moments.

    python replicate/s3_sft_data.py runs/base-train.jsonl --keep 2 --out runs/sft.jsonl

From every request: its `keep` best tries, if the program needed no repair and the recogniser's score reaches `floor`.
The program is written in its canonical form. A request with no good try gives nothing: SFT must not teach failures.

Why 0.2 and not 0.5 ("the first guess was right")? The recogniser picks among more than 600 names, so a clear turnip loses
to "radish". At 0.5 the untrained model's 6,992 tries gave 262 examples of 142 things; at 0.2 they give 715 of 290, and by
eye those still show the thing. Below 0.2 many do not.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wcfw import task  # noqa: E402


def choose(records, keep, floor):
    by_ask = collections.defaultdict(list)
    for r in records:
        if r["split"] != "train":
            raise SystemExit(f"{r['thing']!r} is from the {r['split']} split: only training things may become SFT rows")
        by_ask[(r["thing"], r["ask"])].append(r)
    for (thing, ask), tries in sorted(by_ask.items()):
        good = [r for r in tries if r["painted"] and not r["slips"] and r["recognised"] >= floor]
        seen = set()
        for r in sorted(good, key=lambda r: -r["reward"]):
            if r["program"] not in seen and len(seen) < keep:
                seen.add(r["program"])
                yield {"messages": [*task.row(thing, ask, "train")["messages"], {"role": "assistant", "content": r["program"]}]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scored", nargs="+")
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--floor", type=float, default=0.2)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    records = [json.loads(line) for path in args.scored for line in open(path)]
    rows = list(choose(records, args.keep, args.floor))
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    result = {"examples": len(rows), "requests_with_an_example": len({r["messages"][1]["content"] for r in rows}), "requests": len({(r["thing"], r["ask"]) for r in records}), "tries": len(records)}
    print(json.dumps(result), "->", args.out)
    return result


if __name__ == "__main__":
    main()
