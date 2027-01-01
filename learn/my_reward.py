"""Write your own reward function and test it, in a second, with nothing to install:   python learn/my_reward.py

1. Change `reward` below. 2. Run. 3. Look at who gets pulled up, and at how often your reward agrees with real votes.
The data are real (learn/reward_data.json): eight tries at one request from version 2's training, and the 141 pairs of its final
blind vote where the owner made a choice. Only practise here: a reward for a new run needs new votes, because tuning on these
until the number looks good teaches the reward these votes, not the taste.
"""
import json
import math
from pathlib import Path

LIMIT = 8192  # a program longer than this is cut off and paints nothing


def reward(t):
    """One try in, one number out. Higher is better. You may use:
    t["painted"]   did the program give a picture?
    t["judge"]     0..1, how often a vision model preferred it to the others
    t["fit"]       how clearly CLIP sees the request in it, roughly -5 (not at all) to 15 (very clearly)
    t["unlike"]    how different it looks from the other tries, about 0.05 to 0.2
    t["tokens"]    the length of the program
    """
    if not t["painted"]:
        return 0.0
    too_long = max(0.0, (t["tokens"] - 5500) / (LIMIT - 5500))
    return t["judge"] + 0.25 * t["unlike"] - 0.25 * too_long  # version 2's reward


def sees_it(fit):
    """`fit` squeezed to 0..1. Try:  return 0.5 * t["judge"] + 0.5 * sees_it(t["fit"])"""
    return 1 / (1 + math.exp(-(fit - 4) / 3))


def advantages(rewards, scale=0.25):
    """What the training step uses: how much better than the average of its group."""
    mean = sum(rewards) / len(rewards)
    return [(r - mean) / scale for r in rewards]


def agreement(votes):
    """Share of the owner's choices that the reward gets right; equal rewards count half."""
    hit = 0.0
    for v in votes:
        a, b = (reward({"painted": True, "unlike": 0.0, **v[k]}) for k in ("chosen", "other"))
        hit += 1.0 if a > b else 0.5 if a == b else 0.0
    return hit / len(votes)


def main():
    data = json.loads((Path(__file__).parent / "reward_data.json").read_text())
    group = data["group"]
    r = [reward(t) for t in group]
    print(data["request"])
    print("try  reward  advantage")
    for t, x, a in sorted(zip(group, r, advantages(r)), key=lambda z: -z[1]):
        print(f"{t['try']:3}  {x:6.3f}  {a:+9.2f}  {'pulled up' if a > 0 else 'pushed down' if a < 0 else 'nothing':11} {'#' * round(abs(a) * 8)}{'' if t['painted'] else '  (painted nothing)'}")
    if max(r) - min(r) < 1e-9:
        print("WARNING: all rewards are equal, so this group teaches nothing.")
    if max((x for t, x in zip(group, r) if not t["painted"]), default=-9) >= min(x for t, x in zip(group, r) if t["painted"]):
        print("WARNING: a program that painted nothing scores as well as a painting.")
    n = len(data["votes"])
    p = agreement(data["votes"])
    print(f"agrees with {p:.0%} of {n} real choices (a coin: 50%; give or take about {100 * 1.96 * math.sqrt(p * (1 - p) / n):.0f} points)")


if __name__ == "__main__":
    main()
