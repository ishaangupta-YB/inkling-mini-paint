"""Step 5: GRPO on Fireworks Serverless Training, free tier only.

    python replicate/s5_rl.py --run-dir runs/smoke --smoke --init <training checkpoint>   # 2 tiny updates: does it connect?
    python replicate/s5_rl.py --run-dir runs/rl --init <training checkpoint of step 4>    # the real run
    python replicate/s5_rl.py --run-dir runs/rl --resume                                  # stopped? go on from the last save

Every update: 16 requests x 8 tries from the CURRENT weights -> paint -> score -> advantages inside each group ->
clipped GRPO loss -> new weights. The dev things are measured every --eval-every updates. The test things never appear.
Not billed, except with --judge: a judge is a normal paid model, so it also needs --pay.
"""
import argparse
import functools
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wcfw  # noqa: E402
from wcfw import advantages, freerun, task  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--init", help="training checkpoint to start from: <account>/<run-id>/step-N")
    p.add_argument("--resume", action="store_true", help="go on from the last save of --run-dir, with its settings")
    p.add_argument("--updates", type=int, default=120)
    p.add_argument("--prompts", type=int, default=16, help="requests an update")
    p.add_argument("--group", type=int, default=8, help="tries a request")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--advantage", choices=advantages.METHODS, default="centered")
    p.add_argument("--recogniser", help="another Hugging Face CLIP-like model for the reward; never the examiner")
    p.add_argument("--taste", action="store_true", help="reward: two recognisers and a little beauty (local and free, about a second a try)")
    p.add_argument("--judge", action="store_true")
    p.add_argument("--pay", action="store_true", help="yes, I accept that the judge is billed")
    p.add_argument("--judge-model", default="accounts/fireworks/models/kimi-k3p1-pro")
    p.add_argument("--judge-weight", type=float, default=0.4)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--strict", action="store_true", help="drop training things that are near-twins of a test thing")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    if args.resume:
        args = argparse.Namespace(**{**json.load(open(Path(args.run_dir) / "args.json")), "resume": True, "workers": args.workers, "run_dir": args.run_dir})
    if args.judge and not args.pay:
        p.error("--judge calls a paid model. Add --pay if you want that; without a judge the run is free.")
    if args.advantage == "signed":
        p.error("signed needs rewards on a scale with a real zero (-4..+4); this kit's reward runs 0..1. Use centered or z_norm.")
    if args.smoke and not args.resume:
        args.updates, args.prompts, args.group, args.eval_every, args.save_every = 2, 2, 4, 1, 1
    return args


def training_rows(count, seed, strict):
    """`count` requests: every wording once in random order, then again in another order, and so on."""
    pool, rng, out = task.rows("train", strict=strict), random.Random(seed), []
    while len(out) < count:
        rng.shuffle(pool)
        out += pool
    return [dict(row, id=f"{row['id']}-{i}") for i, row in enumerate(out[:count])]


def config_of(args, rows):
    from training.recipes.experiment.async_rl_loop_serverless import Config
    from training.utils import WandBConfig

    run, start = Path(args.run_dir), args.init
    if args.resume:
        found = freerun.latest(run)
        if not found:
            raise SystemExit(f"nothing to resume: {run} holds no saved checkpoint")
        start = found[0]
        print(f"going on after update {found[1]}: {start}", flush=True)
    return Config(
        base_model=task.BASE_MODEL, tokenizer_model=task.TOKENIZER, training_tier="free",
        learning_rate=args.lr, lora_rank=args.rank, lora_alpha=args.alpha, weight_decay=0.0, grad_clip_norm=1.0,
        completions_per_prompt=args.group, prompt_groups_per_step=args.prompts, min_group_size=max(2, args.group // 2),
        max_completion_tokens=task.MAX_NEW_TOKENS, max_seq_len=4096, temperature=1.0,
        max_rows=len(rows), epochs=1, shuffle=False, max_concurrency_rollout_sample=max(args.concurrency, args.group),
        snapshot_prefix="wc", log_path=str(run), metrics_file=str(run / "metrics.jsonl"),
        init_from_checkpoint=start, resolved_rows_offset=0 if start and not args.resume else None,
        dcp_save_interval=args.save_every, wandb=WandBConfig(entity=None, project="watercolor"),
    )  # fmt: skip


def main(argv=None):
    args = parse(argv)
    from training.recipes.experiment import async_rl_loop_serverless as recipe
    from training.utils.progress import TerminalProgress
    from training.utils.rl.heldout import make_heldout_evaluation
    from training.utils.rl.losses import has_reward_variance
    from wcfw.reward import REWARD_MODEL, TEST_MODEL, Recogniser, Taste, openai_judge
    from wcfw.rollout import Task, dev_metrics, make_rollout_fn

    assert args.recogniser != TEST_MODEL, "the examiner must not be the reward"
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        if freerun.latest(run):
            raise SystemExit(f"{run} already holds a run: use --resume, or another --run-dir")
        (run / "args.json").write_text(json.dumps(vars(args), indent=1))
    rows = training_rows(args.updates * args.prompts, args.seed, args.strict)
    held = set(task.things("dev") + task.things("test") + task.things("wide"))
    assert not held & {r["thing"] for r in rows}, "a held-out thing is among the training requests"
    dev = task.rows("dev", every_wording=False)[: 4 if args.smoke else None]
    eyes = Taste(task.labels()[1]) if getattr(args, "taste", False) else Recogniser(args.recogniser or REWARD_MODEL, task.labels()[1])
    this = Task(recogniser=eyes, judge=openai_judge(args.judge_model) if args.judge else None, w_judge=args.judge_weight, renderer_name=task.RENDERER, workers=args.workers, log=str(run / "tries.jsonl"))
    freerun.key()
    os.environ["FIREWORKS_TRAINING_TIER"] = "free"
    with freerun.slot(), TerminalProgress(accuracy_metric="eval/read", run_dir=run, title=f"Watercolor RL · {run.name}") as progress:
        result = recipe.main(
            config_of(args, rows), rows=rows, rollout_fn_factory=functools.partial(make_rollout_fn, task=this),
            advantage_fn=advantages.method(args.advantage), dynamic_filter_fn=has_reward_variance,
            evaluation_fn=make_heldout_evaluation(dev, samples_per_row=2 if args.smoke else 4, metrics_fn=dev_metrics, max_concurrency=args.concurrency),
            evaluation_interval=args.eval_every, progress_fn=progress,
        )  # fmt: skip
    (run / "result.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(result, indent=1, default=str))
    return result


if __name__ == "__main__":
    main()
