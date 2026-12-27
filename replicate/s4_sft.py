"""Step 4: supervised fine-tuning on the free tier, with Fireworks' own recipe.

    python replicate/s4_sft.py data/sft.jsonl --run-dir runs/sft

A tenth of the rows (at most 100) is held back to watch the loss on examples it does not train on. Prints the training
checkpoint that step 5 starts from, and frees the slot. Rank and alpha must stay the same in step 5.
"""
import argparse
import contextlib
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wcfw import freerun, task  # noqa: E402


def weights_only():
    """For a new round that starts from an earlier model: take its weights, not its optimizer, step or place in the data.
    The recipe's checkpoint code can do this; its SFT loop has no switch for it."""
    from unittest import mock

    from training.utils.checkpoints import TrainingCheckpoints

    real = TrainingCheckpoints.resume
    return mock.patch.object(TrainingCheckpoints, "resume", lambda self, **kw: real(self, **{**kw, "restore_optimizer": False}))


def config_of(args):
    from training.recipes.sft_loop import Config
    from training.utils import WandBConfig

    found = freerun.latest(args.run_dir)  # stopped before? The full reference brings back weights, optimizer, step and place in the data
    if found:
        print(f"going on after step {found[1]}: {found[0]}", flush=True)
    return Config(
        init_from_checkpoint=found[0] if found else args.init, serverless=True, training_tier="free", close_session_on_exit=True, log_path=str(Path(args.run_dir).resolve()),
        base_model=task.BASE_MODEL, tokenizer_model=task.TOKENIZER, renderer_name="inkling2_disable_thinking", dataset=str(Path(args.data).resolve()),
        epochs=args.epochs, batch_size=args.batch, learning_rate=args.lr, warmup_steps=5, weight_decay=0.01, grad_clip_norm=1.0,
        lora_rank=args.rank, lora_alpha=args.alpha, max_seq_len=4096, eval_auto_carveout=True, dcp_save_interval=args.save_every, wandb=WandBConfig(entity=None, project="watercolor"),
    )  # fmt: skip


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--run-dir", default="runs/sft")
    p.add_argument("--init", help="begin a new round from this training checkpoint's weights")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=32)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    freerun.key()
    os.environ["FIREWORKS_TRAINING_TIER"] = "free"
    from training.recipes import sft_loop
    from training.utils.progress import run_with_progress

    fresh = args.init and not freerun.latest(args.run_dir)
    with weights_only() if fresh else contextlib.nullcontext(), freerun.slot():
        result = dict(run_with_progress(sft_loop.main, config_of(args), run_dir=args.run_dir, method="sft", title="Watercolor SFT"))
    Path(args.run_dir, "result.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(result, indent=1, default=str))
    return result


if __name__ == "__main__":
    main()
