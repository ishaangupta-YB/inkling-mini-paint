"""Your first GRPO run: a 21-number "policy" learns to paint an orange. CPU only, about a minute or two.

    python learn/toy_grpo.py                       # train and save figures/toy_grpo.png + learn/toy_grpo.json
    python learn/toy_grpo.py --group 2 --seed 1    # see what a tiny group does

It uses the blog's real renderer (wetpaper.py) and its real stage 2 reward (pigment overlap with a reference),
but swaps the 594B-parameter model for a policy small enough to read. Everything else is the real algorithm:

    sample a GROUP of paintings -> score each -> advantage = (reward - group mean) / group std
    -> nudge the policy so that above-average paintings become more likely, below-average ones less.

The policy has two parts, because the paint language has two kinds of token:
  * numbers (position, size, load, water): a bell curve each; the policy owns the 8 centres `mu`
  * a pigment name: one of 13; the policy owns 13 `logits`, turned into probabilities by softmax
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/halo/competition/watercolor"))
import wetpaper  # noqa: E402

wetpaper.SCALE, wetpaper.PIXELS = 1, 512  # paint at half size: about 4x faster, same language
NAMES = list(wetpaper.PIGMENTS)
#        cx   cy   rx   ry   load water leaf_x leaf_y
START = np.array([170, 330, 70, 60, 35, 60, 330, 330], float)  # a deliberately bad first idea
SPREAD = np.array([28, 28, 18, 18, 9, 9, 28, 28], float)  # how far the policy explores around its idea
LOW, HIGH = np.array([0, 0, 10, 10, 5, 0, 0, 0]), np.array([511, 511, 240, 240, 100, 100, 511, 511])


def program(numbers, pigment):
    """What the "model" writes: two steps of the paint language (the leaf is always olive)."""
    x, y, rx, ry, load, water, lx, ly = np.clip(numbers, LOW, HIGH).tolist()
    return [
        ["ellipse", [x, y, rx, ry], NAMES[pigment], load / 100, water / 100],
        ["dry", 4],
        ["ellipse", [lx, ly, 34, 16], "olive", 0.6, 0.15],
    ]


def density(image):
    """Optical density: how much pigment sits at every pixel (0 = bare paper)."""
    rgb = np.asarray(image.convert("RGB").resize((128, 128), Image.LANCZOS), np.float32)
    d = -np.log(np.clip(rgb / np.array([250, 249, 244], np.float32), 0.03, 1))
    return np.where(d < 0.035, 0, d)


def reward(want, got):
    """The blog's stage 2 idea: 1 = same pigment in the same places, 0 = nothing in common."""
    return float(1 - np.abs(want - got).sum() / max(1e-6, (want + got).sum()))


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def train(target, steps=60, group=8, lr=0.35, seed=0, log=print):
    rng = np.random.default_rng(seed)
    mu, logits, history = START.copy(), np.zeros(13), []
    for step in range(steps + 1):
        probs = softmax(logits)
        # 1. SAMPLE a group of tries from the current policy
        numbers = mu + SPREAD * rng.standard_normal((group, 8))
        pigments = rng.choice(13, size=group, p=probs)
        # 2. SCORE each try: render the program, compare with the target
        images = [wetpaper.render(program(n, p), seed=17).image for n, p in zip(numbers, pigments)]
        r = np.array([reward(target, density(im)) for im in images])
        # 3. ADVANTAGE: how much better than its own group?
        a = (r - r.mean()) / (r.std(ddof=1) + 1e-4)
        history.append(dict(step=step, mean=float(r.mean()), best=float(r.max()), rewards=r.round(4).tolist(),
                            advantages=a.round(3).tolist(), mu=mu.round(2).tolist(), probs=probs.round(4).tolist()))
        if step % 10 == 0:
            log(f"step {step:3d}  mean reward {r.mean():.3f}  best {r.max():.3f}  "
                f"favourite pigment {NAMES[int(probs.argmax())]} ({probs.max():.0%})")
        if step == steps:
            break
        # 4. POLICY GRADIENT: advantage x "direction that makes this try more likely" (= grad of log-probability)
        grad_mu = (a[:, None] * (numbers - mu) / SPREAD**2).mean(0)
        grad_logits = (a[:, None] * (np.eye(13)[pigments] - probs)).mean(0)
        # 5. UPDATE: one step uphill (mu's step is measured in units of its own spread)
        mu = np.clip(mu + lr * SPREAD**2 * grad_mu, LOW, HIGH)
        logits = logits + 3 * lr * grad_logits
    return mu, logits, history


def picture(mu, logits):
    return wetpaper.render(program(mu, int(np.argmax(logits))), seed=17).image


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "learn/toy_grpo.json"))
    args = p.parse_args()
    goal = [["ellipse", [256, 280, 130, 125], "ochre", 0.75, 0.25], ["dry", 4], ["ellipse", [300, 140, 34, 16], "olive", 0.6, 0.15]]
    target_image = wetpaper.render(goal, seed=17).image
    mu, logits, history = train(density(target_image), args.steps, args.group, args.lr, args.seed)
    json.dump(dict(args=vars(args), start=START.tolist(), target=goal, history=history), open(args.out, "w"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    marks = [s for s in (0, 5, 10, 20, 40, args.steps) if s <= args.steps]
    fig, axes = plt.subplots(2, len(marks) + 1, figsize=(2.1 * (len(marks) + 1), 4.9), height_ratios=[1, 1.1])
    for ax, s in zip(axes[0], marks):
        h = history[s]
        ax.imshow(wetpaper.render(program(np.array(h["mu"]), int(np.argmax(h["probs"]))), seed=17).image)
        ax.set_title(f"after {s} updates", fontsize=9); ax.axis("off")
    axes[0][-1].imshow(target_image); axes[0][-1].set_title("target", fontsize=9, fontweight="bold"); axes[0][-1].axis("off")
    for ax in axes[1]:
        ax.remove()
    ax = fig.add_subplot(2, 1, 2)
    for h in history:
        ax.scatter([h["step"]] * len(h["rewards"]), h["rewards"], s=9, color="#c9a36a", alpha=0.6, lw=0)
    ax.plot([h["mean"] for h in history], color="#2f5d8a", lw=2)
    ax.set_xlabel("update"); ax.set_ylabel("reward"); ax.set_ylim(0, 1)
    ax.text(args.steps, history[-1]["mean"] - 0.1, "group mean", color="#2f5d8a", ha="right", fontsize=9)
    ax.text(1, 0.93, f"dots: each of the {args.group} tries in a group", color="#8a6a35", fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle("A tiny policy learns to paint an orange with GRPO (real renderer, real reward)", fontsize=11)
    fig.tight_layout()
    if args.out == str(ROOT / "learn/toy_grpo.json"):
        fig.savefig(ROOT / "figures/toy_grpo.png", dpi=170)
