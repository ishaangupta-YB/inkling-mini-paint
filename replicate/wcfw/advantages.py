"""Three ways to turn a group's rewards into advantages. Each takes the rewards of ONE prompt's tries.

  z_norm    (reward - mean) / std. The formula in the blog. Its stage 2 used it.
  centered  (reward - mean) / scale. Keeps the size of a difference: a near-tie stays a whisper.
  signed    the rule the blog's stage 3 really used: centred / 4, but a try with a negative reward is never pulled
            up and one with a positive reward is never pushed down. Meant for rewards on the -4..+4 scale only.
"""

import functools
import statistics

METHODS = ("z_norm", "centered", "signed")


def z_norm(rewards, eps=1e-4):
    mean = statistics.fmean(rewards)
    std = statistics.stdev(rewards) if len(rewards) > 1 else 1.0
    return [(r - mean) / (std + eps) for r in rewards]


def centered(rewards, scale=0.25):
    mean = statistics.fmean(rewards)
    return [(r - mean) / scale for r in rewards]


def signed(rewards, scale=4.0):
    mean, out = statistics.fmean(rewards), []
    for r in rewards:
        c = (r - mean) / scale
        out.append(min(c, 0.0) if r < 0 else max(c, 0.0) if r > 0 else 0.0)
    return out


def scale_pushes(advantages, tokens):
    """The blog's balance rule over a whole round: shrink the pushes until, weighted by tokens, they do not outweigh
    the pulls. (A net push had 'broken the language' in an earlier run of theirs.) Lists run over every try."""
    pull = sum(a * t for a, t in zip(advantages, tokens, strict=True) if a > 0)
    push = -sum(a * t for a, t in zip(advantages, tokens, strict=True) if a < 0)
    factor = min(1.0, pull / push) if push > 0 else 1.0
    return [a * factor if a < 0 else a for a in advantages]


def method(name, scale=None):
    """The function to hand to Fireworks' recipe as `advantage_fn`."""
    fn = {"z_norm": z_norm, "centered": centered, "signed": signed}[name]
    return functools.partial(fn, scale=scale) if scale is not None and name != "z_norm" else fn
