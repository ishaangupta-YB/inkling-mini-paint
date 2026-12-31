"""No network: rewards, advantages, and that our training records equal those of Fireworks' own recipe."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rl  # noqa: E402

good, bad, ours = {"ok": True, "infra": False}, {"ok": False, "infra": False}, {"ok": False, "infra": True}
tries = [good, good, good, bad, bad, ours]
r = rl.rewards(tries, {(0, 1): 0.9, (0, 2): 0.8, (1, 2): 0.6})
near = lambda x, y: abs(x - y) < 1e-9  # noqa: E731
assert near(r[0], (0.9 + 0.8 + 1 + 1) / 4) and near(r[1], (0.1 + 0.6 + 1 + 1) / 4) and near(r[2], (0.2 + 0.4 + 1 + 1) / 4)
assert near(r[3], 0.125) and near(r[4], 0.125) and r[5] is None  # loses to three, draws with the other failure; ours is left out
a = rl.advantages(r)
assert a[5] is None and near(sum(x for x in a if x is not None), 0) and a[0] > a[1] > a[2] > a[3]
assert rl.advantages([0.5] * 8) == [None] * 8 and rl.advantages([0.1, 0.9, None, None]) == [None] * 4
assert rl.rewards([good] * 4, {})[0] is None  # nothing judged: left out, not scored

assert rl.length_cost(5500, 8192) == 0 and near(rl.length_cost(8192, 8192), 0.25) and near(rl.length_cost(6846, 8192), 0.125) and rl.length_cost(900, 8192) == 0
fine = [{"painted": 0.98, "unlike": 0.12, "cut_off": 0, "left_out": 0}] * 12
assert rl.trouble(fine) is None and rl.trouble(fine[:9]) is None
for k, v in (("painted", 0.85), ("unlike", 0.05), ("cut_off", 9), ("left_out", 30)):
    assert rl.trouble(fine + [{**fine[0], k: v}] * 10) and rl.trouble(fine + [{**fine[0], k: v}]) is None, k
big = {**fine[0], "of": 128}
assert rl.trouble([{**big, "cut_off": 9, "left_out": 30}] * 10) is None  # the same counts out of 128 are fine
assert rl.trouble([{**big, "cut_off": 18}] * 10) and rl.trouble([{**big, "left_out": 60}] * 10)
double = rl.schedule(300, 16)
assert len(double) == 300 and all(len({r["id"] for r in x}) == 16 for x in double[100:])
assert rl.schedule(300, 8)[:20] == rl.schedule(20, 8)  # the long run goes on where the rehearsal stopped

s, t = rl.schedule(20, 8), rl.schedule(20, 8)
assert s == t and len(s) == 20 and all(len(x) == 8 for x in s) and len({r["id"] for x in s for r in x}) == 160
import asks  # noqa: E402

held = {r["thing"] for k in ("dev", "test", "bridge") for r in asks.load(k)}
assert not held & {r["thing"] for n in (8, 16) for x in rl.schedule(300, n) for r in x}

from fireworks.training import sdk  # noqa: E402
from training.utils.rl.losses import PromptGroup, build_policy_datums, combine_prompt_groups  # noqa: E402

prompt, tokens, logprobs = [5, 6, 7], [8, 9, 10, 11], [-0.1, -0.2, -0.3, -0.4]
raw = sdk.Datum(model_input=sdk.ModelInput.from_ints((prompt + tokens)[:-1]), loss_fn_inputs={"target_tokens": sdk.TensorData(data=(prompt + tokens)[1:], dtype="int64", shape=[6])})
theirs = build_policy_datums(combine_prompt_groups([PromptGroup(data=[raw], advantages=[0.7], prompt_len=3, rewards=[1.0], inf_logprobs=[[0.0, 0.0] + logprobs])]))[0]
mine = rl.datum(prompt, tokens, logprobs, 0.7)
assert mine.model_input == theirs.model_input
for k in theirs.loss_fn_inputs:
    x, y = mine.loss_fn_inputs[k], theirs.loss_fn_inputs[k]
    assert x.dtype == y.dtype and x.shape == y.shape and all(abs(p - q) < 1e-6 for p, q in zip(x.data, y.data)), k
assert set(mine.loss_fn_inputs) == set(theirs.loss_fn_inputs)
print("rewards, advantages, schedule and training records are right")
