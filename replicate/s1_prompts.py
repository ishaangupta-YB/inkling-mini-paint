"""Step 1: write the request files. `--expand` first asks Inkling for a fuller wording of every extra thing.

    python replicate/s1_prompts.py                 # runs/prompts/{train,dev,test,wide}.jsonl, free
    python replicate/s1_prompts.py --expand        # the same, after about 300 short calls (a few cents) for the wordings

A wording says view, colour and parts ("a green crocodile seen from the side, its whole body, its long snout to the
left, on short legs"): the blog's requests have this form, and a model paints better from it than from a bare name.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wcfw  # noqa: E402
from wcfw import task  # noqa: E402

ASK = """Write how a simple children's-book picture of a thing should look, as one phrase of 10 to 25 words that starts with "a" or "an" (or no article for a plural). Say the view, the main colours and the two or three parts that make it recognisable. No style words, no background, no full stop.
Examples:
crocodile -> a green crocodile seen from the side, its whole body, its long snout to the left, on short legs
violin -> a brown violin standing upright, seen from the front, with four strings and a dark neck
Give {n} different phrases for the thing "{thing}", one a line, nothing else."""


def usable(line, thing):
    words = line.split()
    return 6 <= len(words) <= 32 and re.fullmatch(r"[\w ,'\-]+", line) and any(w[:4] in line.lower() for w in thing.lower().split())


def expand(per_thing, model):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["FIREWORKS_API_KEY"], base_url="https://api.fireworks.ai/inference/v1", max_retries=5)

    def one(thing):
        reply = client.chat.completions.create(model=model, messages=[{"role": "user", "content": ASK.format(n=per_thing, thing=thing)}], max_tokens=2000, temperature=0.8, reasoning_effort="low").choices[0].message.content or ""
        lines = [re.sub(r"^[\s\-*\d.)]+", "", x).strip().rstrip(".") for x in reply.splitlines()]
        return thing, [x for x in lines if usable(x, thing)][:per_thing]

    names = [x for part in task.extra() for x in part]
    with ThreadPoolExecutor(8) as pool:
        got = {thing: views for thing, views in pool.map(one, names) if views}
    task.VIEWS.write_text(json.dumps(got, indent=1, ensure_ascii=False))
    print(f"{len(got)} of {len(names)} things have a fuller wording -> {task.VIEWS}. Read a few before you train on them.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expand", action="store_true")
    p.add_argument("--per-thing", type=int, default=3)
    p.add_argument("--model", default=task.BASE_MODEL)
    p.add_argument("--strict", action="store_true", help="leave out training things that are near-twins of a test thing (mug / cup)")
    args = p.parse_args()
    if args.expand:
        expand(args.per_thing, args.model)
    folder = wcfw.ROOT / "runs/prompts"
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test", "wide"):
        rows = task.rows(split, strict=args.strict, every_wording=split == "train")
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{split:6} {len(rows):4} requests, {len({r['thing'] for r in rows}):4} things")
