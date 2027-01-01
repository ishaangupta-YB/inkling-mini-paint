"""On the free tier, $0: does one training call with all tries give the same gradient as one call per request, and how long does each take?

    python v2/test_batch.py runs_v2/long        starts from that run's last save; nothing is saved, the learning rate is 1e-12
Ways in turn: apart, together, apart, together. The gradient's length before clipping and the summed loss have to agree.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import asks
import free
import rl
from fireworks.training import sdk
from training.utils.client import GradAccNormalization

saved = json.loads((Path(sys.argv[1]) / "state.json").read_text())["saved"]
system = (rl.HERE / "system_corner.txt").read_text()
with free.FreeRun() as run:
    run.client.load_state_with_optimizer(saved).result()
    run.snapshot(f"batchtest{int(time.time()) % 100000}")
    prompts = [run.prompt([{"role": "system", "content": system}, {"role": "user", "content": r["ask"]}]) for r in asks.load("train")[:16]]
    begun = time.time()
    with ThreadPoolExecutor(24) as pool:
        got = list(pool.map(lambda ids: run.ask(ids, 4, 8192), prompts))
    print(f"64 tries in {time.time() - begun:.0f} s", flush=True)
    groups = [[rl.datum(ids, t, p, a) for (t, p, _), a in zip(g, (1.5, 0.4, -0.6, -1.3))] for ids, g in zip(prompts, got)]
    config = {"clip_low_threshold": 1 - rl.CLIP_LOW, "clip_high_threshold": 1 + rl.CLIP_HIGH}
    for way in ("apart", "together", "apart", "together"):
        begun = time.time()
        calls = groups if way == "apart" else [[d for g in groups for d in g]]
        out = [f.result() for f in [run.client.forward_backward(c, "ppo", loss_fn_config=config) for c in calls]]
        middle = time.time()
        step = run.client.optim_step(sdk.AdamParams(learning_rate=1e-12, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.0, grad_clip_norm=1.0), grad_accumulation_normalization=GradAccNormalization.NUM_LOSS_TOKENS, emit_grad_norm_metrics=True).result()
        m = step.metrics
        print(way, {"calls": len(calls), "loss": round(sum(o.metrics["loss:sum"] for o in out), 4), "grad_norm_pre_norm": m["grad_norm_pre_norm"], "grad_norm": m["grad_norm"], "secs": round(middle - begun), "step secs": round(time.time() - middle)}, flush=True)
