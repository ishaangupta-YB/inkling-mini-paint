"""One try, start to finish: ask the model on Fireworks, paint its program here, score it, hand it to the trainer.

`make_rollout_fn(setup, task=...)` is what Fireworks' recipe `async_rl_loop_serverless` wants: it calls the returned
function once per try and does the rest (grouping, advantages, clipped GRPO loss, publishing new weights).
"""

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any

from wcfw.reward import GroupJudge, combine, paint, painters


@dataclass
class Task:
    recogniser: Any  # wcfw.reward.Recogniser
    judge: Any = None  # an `ask` from openai_judge(), or None
    w_judge: float = 0.4
    renderer_name: str = "inkling2_disable_thinking"
    workers: int = 4
    log: str | None = None  # every try is appended here as one JSON line


def patient(call, waits=(15, 30, 60, 120, 240, 300)):
    """`call`, asked again later after a dropped connection or a "busy" answer (429, 5xx) that outlasted the SDK's own
    retries. Fireworks' recipe ends the run after one lost connection or five busy answers in a row; on the free tier both
    are ordinary. A sample changes nothing, so asking again is safe. The waits are spread, so tries do not return together."""
    import random

    import httpx

    def passing(error):
        status = getattr(error, "final_status", None)
        return isinstance(error, httpx.TransportError) or status == 429 or (status or 0) >= 500

    async def ask(*args, **kwargs):
        for wait in waits:
            try:
                return await call(*args, **kwargs)
            except Exception as error:  # noqa: BLE001  anything that will not pass by itself is raised again
                if not passing(error):
                    raise
                wait *= 0.7 + 0.6 * random.random()
                print(f"no answer ({error!r}"[:130] + f"), asking again in {wait:.0f} s", flush=True)
            await asyncio.sleep(wait)
        return await call(*args, **kwargs)

    return ask


def make_rollout_fn(setup, *, task: Task):
    from training.renderer import get_text_content
    from training.utils.rl.rollout import single_turn_renderer_rollout

    from wcfw.opened import renderer_for

    renderer = renderer_for(setup.tokenizer, setup.tokenizer_id, task.renderer_name)
    pool = painters(task.workers)
    one_at_a_time = asyncio.Lock()  # the recogniser is one model in this process
    judge = GroupJudge(task.judge, setup.completions_per_prompt) if task.judge else None
    log = open(task.log, "a", buffering=1) if task.log else None

    async def rollout_fn(row, row_index=0, epoch=0, sample_index=0, evaluation=False):
        seen, handed_in = {}, False
        key = (row["id"], epoch, row_index)

        async def score(_row, message, clean):
            nonlocal handed_in
            text = get_text_content(message)
            # the renderer gives text only for a finished message, so a reply cut off by the token limit arrives empty
            painted = await asyncio.get_running_loop().run_in_executor(pool, paint, text, clean or bool(text.strip()))
            read = {"margin": None, "recognised": 0.0, "read": 0, "top": None}
            if painted.ok:
                async with one_at_a_time:
                    read = (await asyncio.to_thread(task.recogniser.score, [painted.image()], [row["thing"]]))[0]
            rank = None
            if judge and not evaluation:  # evaluation runs may hold other group sizes, and need no ranking
                handed_in = True
                rank = await judge.rank(key, sample_index, row["ask"], painted.png if painted.ok else None)
            reward = combine(painted, read["recognised"], rank, task.w_judge)
            seen.update(read, painted=painted.ok, why=painted.why, rank=rank, reward=reward, reply=text, steps=painted.steps)
            return reward

        try:
            run = await single_turn_renderer_rollout(
                row, renderer=renderer, sample_with_prompt_tokens=patient(setup.sampler.sample_with_prompt_tokens),
                message_builder=lambda r: r["messages"], reward_fn=score, sample_kwargs=setup.sample_kwargs, tokenizer=setup.tokenizer,
            )  # fmt: skip
        finally:
            if judge and not evaluation and not handed_in:  # this try failed: its siblings must not wait for it
                judge.hand_in(key, sample_index, row["ask"], None)
        if run is not None:
            run.info = seen  # for the evaluation metrics below
            if log:
                log.write(json.dumps({"time": round(time.time()), "thing": row["thing"], "ask": row["ask"], "evaluation": evaluation, "epoch": epoch, "k": sample_index, **seen}) + "\n")
        return run

    async def close():
        pool.shutdown(wait=False, cancel_futures=True)
        if log:
            log.close()

    rollout_fn.aclose = close
    return rollout_fn


def dev_metrics(rows, runs):
    """What the recipe logs at each evaluation. A dropped try counts as a miss."""
    asked = sum(len(group) for group in runs)
    infos = [run.info for group in runs for run in group if run is not None and getattr(run, "info", None)]
    share = lambda key: sum(bool(i[key]) for i in infos) / max(1, asked)  # noqa: E731
    return {"eval/read": share("read"), "eval/painted": share("painted"), "eval/reward": sum(i["reward"] for i in infos) / max(1, asked), "eval/samples": float(len(infos))}

