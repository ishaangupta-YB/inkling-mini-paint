"""Step 2 and the last step: sample a model on a request file, paint and score every try, write one JSON line a try.

    # the untrained model on the blog's test, scored by the blog's examiner (should land near 0.234)
    python replicate/s2_sample.py --split test --k 8 --examiner test --out runs/base-test.jsonl
    # raw material for SFT: 16 tries of every training request, scored by the reward's recogniser
    python replicate/s2_sample.py --split train --k 16 --out runs/base-train.jsonl
    # a checkpoint (the path that training printed)
    python replicate/s2_sample.py --split dev --k 8 --examiner test --checkpoint <account>/<run-id>/<name> --out runs/x-dev.jsonl

Sampling without a training run is billed: roughly $0.40 per 1,000 tries at $0.30 / $1.00 per million tokens.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wcfw  # noqa: E402
from wcfw import task  # noqa: E402
from wcfw.reward import REWARD_MODEL, TEST_MODEL, Recogniser, combine, paint, painters  # noqa: E402


def text_of(renderer, tokens):
    from training.renderer import get_text_content

    return get_text_content(renderer.parse_response(list(tokens))[0])


def sample(rows, k, checkpoint, renderer_name, max_tokens, threads):
    """-> [(row, [reply, ...])]: temperature 1 and top_p 1, as the blog's test."""
    from fireworks.training.sdk import FiretitanServiceClient, types
    from training.utils import build_renderer, load_tokenizer

    tokenizer = load_tokenizer(task.TOKENIZER)
    renderer = build_renderer(tokenizer, task.TOKENIZER, renderer_name, load_image_processor=False)
    service = FiretitanServiceClient(api_key=os.environ["FIREWORKS_API_KEY"], base_url="https://api.fireworks.ai/training/v1/serverless")
    which = {"model_path": checkpoint} if checkpoint else {"base_model": task.BASE_MODEL}
    sampler = service.create_sampling_client(tokenizer=tokenizer, **which)
    params = types.SamplingParams(max_tokens=max_tokens, temperature=1.0, top_p=1.0, stop=renderer.get_stop_sequences())

    def one(row):
        result = sampler.sample(prompt=renderer.build_generation_prompt(row["messages"]), num_samples=k, sampling_params=params).result()
        return row, [text_of(renderer, s.tokens or []) for s in result.sequences]

    try:
        with ThreadPoolExecutor(threads) as pool:
            for i, got in enumerate(pool.map(one, rows), 1):
                if i % 20 == 0:
                    print(f"  sampled {i} of {len(rows)} requests", flush=True)
                yield got
    finally:
        sampler.close()


def score(got, recogniser, workers):
    """Paints and scores: one record a try."""
    jobs = [(row, k, reply) for row, replies in got for k, reply in enumerate(replies)]
    with painters(workers) as pool:
        painted = list(pool.map(paint, [reply for _, _, reply in jobs], chunksize=4))
    fine = [i for i, p in enumerate(painted) if p.ok]
    reads = dict(zip(fine, recogniser.score([painted[i].image() for i in fine], [jobs[i][0]["thing"] for i in fine])))
    for i, ((row, k, reply), p) in enumerate(zip(jobs, painted)):
        r = reads.get(i, {"margin": None, "recognised": 0.0, "read": 0, "top": None})
        yield {"thing": row["thing"], "ask": row["ask"], "split": row["split"], "k": k, "painted": p.ok, "why": p.why, **r, "slips": p.slips, "steps": p.steps, "reward": combine(p, r["recognised"], None), "program": p.program, "reply": reply}, p.png


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("train", "dev", "test", "wide"), required=True)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--checkpoint", help="sampler checkpoint path; leave out for the model as released")
    p.add_argument("--examiner", choices=("reward", "test"), default="reward", help="test: the blog's SigLIP2-base")
    p.add_argument("--renderer", default=task.RENDERER, help="inkling2 lets the model think first (raise --max-tokens)")
    p.add_argument("--max-tokens", type=int, default=task.MAX_NEW_TOKENS + 20, help="20 more than the blog: here the model also writes its two header tokens")
    p.add_argument("--limit", type=int)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--pictures", help="also save every painting in this folder")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows = task.rows(args.split, every_wording=args.split == "train")[: args.limit]
    # the blog's own test uses the blog's own 359 labels, so that the number compares; the others see every label
    labels = task.labels()[0 if args.split == "test" else 1]
    recogniser = Recogniser(TEST_MODEL if args.examiner == "test" else REWARD_MODEL, labels)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    records = []
    with open(args.out, "w") as out:
        got = list(sample(rows, args.k, args.checkpoint, args.renderer, args.max_tokens, args.threads))
        for record, png in score(got, recogniser, args.workers):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)
            if args.pictures and png:
                Path(args.pictures).mkdir(parents=True, exist_ok=True)
                (Path(args.pictures) / f"{record['thing'].replace(' ', '-')}-{record['k']}.png").write_bytes(png)
    n = max(1, len(records))
    print(f"{len(records)} tries | painted {sum(r['painted'] for r in records) / n:.3f} | read as the thing {sum(r['read'] for r in records) / n:.4f} | {recogniser.name} -> {args.out}")
