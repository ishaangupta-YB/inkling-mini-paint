"""Step 2 and the last step: sample a model on a request file, paint and score every try, write one JSON line a try.

    # the untrained model on the blog's test, scored by the blog's examiner (should land near 0.234)
    python replicate/s2_sample.py --split test --k 8 --examiner test --out runs/base-test.jsonl
    # raw material for SFT: 16 tries of every training request, scored by the reward's recogniser
    python replicate/s2_sample.py --split train --k 16 --out runs/base-train.jsonl
    # a trained model: the TRAINING checkpoint that steps 4 and 5 report
    python replicate/s2_sample.py --split dev --k 8 --examiner test --checkpoint <account>/<run-id>/<name> --out runs/x-dev.jsonl

Not billed: everything is sampled from a snapshot inside a free-tier run (wcfw/freerun.py). Several files at once share one
run, which saves the minutes it takes to open:  --split test wide dev --out runs/base-{split}.jsonl
Stopped half-way? The same command goes on where it stopped (--fresh begins again).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wcfw import task  # noqa: E402
from wcfw.reward import REWARD_MODEL, TEST_MODEL, Recogniser, combine, paint, painters  # noqa: E402

CHUNK = 25  # requests sampled, painted, scored and written together: what a crash can lose


def score(got, recogniser, pool):
    """Paints and scores: one (record, picture) a try."""
    jobs = [(row, k, reply) for row, replies in got for k, reply in enumerate(replies)]
    painted = list(pool.map(paint, [reply for _, _, reply in jobs], chunksize=4))
    fine = [i for i, p in enumerate(painted) if p.ok]
    reads = dict(zip(fine, recogniser.score([painted[i].image() for i in fine], [jobs[i][0]["thing"] for i in fine])))
    for i, ((row, k, reply), p) in enumerate(zip(jobs, painted)):
        r = reads.get(i, {"margin": None, "recognised": 0.0, "read": 0, "top": None})
        yield {"thing": row["thing"], "ask": row["ask"], "split": row["split"], "k": k, "painted": p.ok, "why": p.why, **r, "slips": p.slips, "steps": p.steps, "reward": combine(p, r["recognised"], None), "program": p.program, "reply": reply}, p.png


def report(path, name):
    records = [json.loads(line) for line in open(path)]
    n = max(1, len(records))
    result = {"file": Path(path).name, "examiner": name, "tries": len(records), "things": len({r["thing"] for r in records}), "painted": round(sum(r["painted"] for r in records) / n, 4), "read": round(sum(r["read"] for r in records) / n, 4), "reward": round(sum(r["reward"] for r in records) / n, 4)}
    print(json.dumps(result), flush=True)
    return result


def main(argv=None, run=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", nargs="+", choices=("train", "dev", "test", "wide"), required=True)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--checkpoint", help="TRAINING checkpoint; leave out for the model as released")
    p.add_argument("--examiner", choices=("reward", "test"), default="reward", help="test: the blog's SigLIP2-base")
    p.add_argument("--renderer", default=task.RENDERER, help="inkling2 lets the model think first (raise --max-tokens)")
    p.add_argument("--max-tokens", type=int, default=task.MAX_NEW_TOKENS)
    p.add_argument("--limit", type=int, help="only the first N requests of a split")
    p.add_argument("--shuffle", action="store_true", help="mixed order (else by name), so that a run stopped early covers everything")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--pictures", help="also save every painting in this folder ({split} is filled in)")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--out", required=True, help="{split} is filled in")
    args = p.parse_args(argv)
    if len(args.split) > 1 and "{split}" not in args.out:
        p.error("several splits need {split} in --out")
    todo = []
    for split in args.split:
        out = Path(args.out.format(split=split))
        out.parent.mkdir(parents=True, exist_ok=True)
        if args.fresh:
            out.unlink(missing_ok=True)
        done = {json.loads(line)["ask"] for line in open(out)} if out.exists() else set()
        rows = task.rows(split, every_wording=split == "train")
        if done - {r["ask"] for r in rows}:  # two wordings in one file would compare unlike things
            raise SystemExit(f"{out} holds requests that are no longer asked (the wordings changed): move it away or use --fresh")
        rows = [r for r in rows[: args.limit] if r["ask"] not in done]
        if args.shuffle:
            random.Random(0).shuffle(rows)
        todo.append((split, out, rows))
    examiner = TEST_MODEL if args.examiner == "test" else REWARD_MODEL
    # the blog's own test uses the blog's own 359 labels, so that the number compares; the others see every label
    eyes = {split: Recogniser(examiner, task.labels()[0 if split == "test" else 1]) for split, _, rows in todo if rows}
    if eyes:
        from wcfw.freerun import FreeRun

        with painters(args.workers) as pool, (run or FreeRun(args.checkpoint, renderer_name=args.renderer)) as free:
            for split, out, rows in todo:
                for start in range(0, len(rows), CHUNK):
                    got = list(free.sample(rows[start : start + CHUNK], args.k, args.max_tokens, threads=args.threads))
                    records = list(score(got, eyes[split], pool))
                    with open(out, "a") as file:  # a chunk is written whole or not at all
                        file.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r, _ in records))
                    print(f"{split}: {min(start + CHUNK, len(rows))} of {len(rows)} requests done", flush=True)
                    if args.pictures:
                        folder = Path(args.pictures.format(split=split))
                        folder.mkdir(parents=True, exist_ok=True)
                        for r, png in records:
                            if png:
                                (folder / f"{r['thing'].replace(' ', '-')}-{r['k']}.png").write_bytes(png)
    return [report(out, examiner) for _, out, _ in todo]


if __name__ == "__main__":
    main()
