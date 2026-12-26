"""Draws every chart of the guides from figures/data.json.   python figures/make_figures.py"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "third_party/halo/competition/watercolor"))
import common, wcpaint  # noqa: E401,E402

D = json.load(open(HERE / "data.json"))
INK, SOFT, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.axisbelow": True, "savefig.dpi": 170, "figure.facecolor": "white"})
pic = lambda text: common.paint(wcpaint.read(text)[0]).image.resize((400, 400))  # noqa: E731


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.tick_params(length=0)


def one_group():
    g = D["group"]; r = np.array(g["rewards"]); z = (r - r.mean()) / r.std(ddof=1)
    fig, axes = plt.subplots(2, 8, figsize=(13, 4.3), height_ratios=[1.25, 1], layout="constrained")
    for i in range(8):
        a = axes[0][i]; a.imshow(pic(g["programs"][i])); a.axis("off")
        a.set_title(f"try {i + 1}   score {r[i]:+g}" if r[i] else f"try {i + 1}   score 0", loc="center", fontsize=10)
        b = axes[1][i]; vals = [z[i], g["trained"][i]]
        b.bar([0, 1], vals, width=0.62, color=[BLUE, ORANGE]); b.axhline(0, color="#999999", lw=0.8)
        for x, v in enumerate(vals):
            b.text(x, v + (0.08 if v >= 0 else -0.08), f"{v:+.2f}" if v else "0", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
        b.set_ylim(-1.75, 1.6); b.set_xlim(-0.6, 1.6); b.axis("off")
    fig.suptitle(f'Eight real tries at "{g["ask"]}"', x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)], labels=["advantage by the textbook formula (the blog's)", "advantage the team really trained on"], loc="outside lower left", ncols=2, frameon=False)
    fig.savefig(HERE / "one_group.png"); plt.close(fig)


def paint_language():
    steps = [("wet 256 256 170 150 90\nellipse sky 80 60 256 256 90 80", "wet, then an ellipse", "the paper was damp first:\nthe edge runs"),
             ("ellipse sky 80 15 256 256 110 95", "ellipse", "a filled oval on dry paper:\ncrisp edge"),
             ("wash vermilion 70 15 256 90 330 200 440 215 360 300 385 415 256 350 127 415 152 300 72 215 182 200", "wash", "a filled shape through\ncorner points"),
             ("stroke umber 8 80 10 90 380 180 160 300 350 420 130", "stroke", "a brush line that swells\nand tapers"),
             ("ellipse lemon 90 10 205 256 110 110\ndry 4\nellipse sky 80 10 310 256 110 110", "dry, then overlap", "let it dry, then overlap:\npaint only darkens"),]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.7), layout="constrained")
    for ax, (code, name, note) in zip(axes, steps):
        ax.imshow(pic(code)); ax.axis("off"); ax.set_title(name, loc="center"); ax.text(0.5, -0.03, note, transform=ax.transAxes, ha="center", va="top", fontsize=9, color=SOFT)
    fig.savefig(HERE / "paint_language.png"); plt.close(fig)


def new_things():
    R = D["rounds"]; x = [r["round"] for r in R]; old = [r["things"] - r["new"] for r in R]
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained"); grid(ax)
    ax.bar(x, [r["new"] for r in R], color=BLUE, width=0.75, edgecolor="white"); ax.bar(x, old, bottom=[r["new"] for r in R], color="#c9d3de", width=0.75, edgecolor="white")
    ax.set_title("After a few rounds the same things come round again"); ax.set_xlabel("stage 3 round"); ax.set_ylabel("things painted"); ax.set_xticks([1, 5, 10, 15, 20, 24])
    ax.legend(["never painted before", "painted in an earlier round"], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, frameon=False, fontsize=9)
    fig.savefig(HERE / "new_things.png"); plt.close(fig)


def curves():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), layout="constrained"); (a, b), (c, d) = axes
    for ax in axes.flat: grid(ax)
    xs = range(7, 15); a.plot(xs, D["stage1"]["best"], color=ORANGE, lw=2, marker="o", ms=5); a.plot(xs, D["stage1"]["all"], color=BLUE, lw=2, marker="o", ms=5)
    a.text(14, D["stage1"]["best"][-1] + 0.007, "best copy of each example", ha="right"); a.text(14, D["stage1"]["all"][-1] - 0.02, "all copies", ha="right"); a.set_ylim(0.5, 0.75); a.set_title("Stage 1: how closely copies match (rises)"); a.set_xlabel("step")
    xs = range(1, 6); b.plot(xs, D["stage2"]["best"], color=ORANGE, lw=2, marker="o", ms=5); b.plot(xs, D["stage2"]["all"], color=BLUE, lw=2, marker="o", ms=5)
    b.text(5, 0.485, "best of three", ha="right"); b.text(5, 0.427, "mean", ha="right"); b.set_ylim(0.3, 0.55); b.set_xticks(list(xs)); b.set_title("Stage 2: similarity from words alone (nearly flat)"); b.set_xlabel("step")
    R = [r for r in D["rounds"] if r["round"] > 1]; x = [r["round"] for r in R]
    c.plot(x, [100 * r["disaster"] for r in R], color=ORANGE, lw=2, marker="o", ms=5); c.plot(x, [100 * r["superb"] for r in R], color=BLUE, lw=2, marker="o", ms=5)
    c.set_ylim(0, 12); c.set_title("Stage 3: disasters fade; +4 is rationed by the rubric"); c.set_xlabel("round"); c.set_ylabel("% of painted tries"); c.text(6.2, 10.1, "judged a disaster (−4)"); c.text(24, 6.4, "judged near perfect (+4)", ha="right")
    H = D["held"]["rounds"]; d.axhline(100 * D["held"]["released"], color="#999999", lw=1, ls=(0, (4, 3))); d.text(31, 25, "released model 23.4%", ha="right", color=SOFT)
    d.fill_between([12.6, 31.4], 57, 64.5, color=AQUA, alpha=0.13, lw=0); d.plot([0] + [h[0] for h in H], [100 * D["held"]["stage2"]] + [100 * h[1] for h in H], color=AQUA, lw=2, marker="o", ms=5)
    d.annotate("end of stage 2: 52.9%", (0, 52.9), (1.2, 44), arrowprops=dict(arrowstyle="-", color="#999999")); d.set_ylim(0, 80); d.set_title("Held-out test: a jump, then a plateau"); d.set_xlabel("stage 3 round"); d.set_ylabel("% read as the thing asked for"); d.text(31, 68, "from round 13 on: 57 to 64%", ha="right")
    fig.savefig(HERE / "curves.png"); plt.close(fig)


def eye_and_examiner():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), layout="constrained", sharey=True)
    for ax, key, title, who in ((axes[0], "read_by_votes", "Against 640 human votes", "score given by a human"), (axes[1], "read_by_judge", "Against the AI judge", "score given by the judge")):
        V = D[key]; grid(ax); ax.bar(range(7), [100 * v[1] for v in V], color=BLUE, width=0.66)
        for i, v in enumerate(V):
            ax.text(i, 100 * v[1] + 1.5, f"{100 * v[1]:.0f}%", ha="center"); ax.text(i, 3, f"{v[2]} tries", ha="center", color="white", fontsize=8)
        ax.set_xticks(range(7), [f"{v[0]:+g}" if v[0] else "0" for v in V]); ax.set_ylim(0, 100); ax.set_xlabel(who); ax.set_title(title)
    axes[0].set_ylabel("% the examiner names correctly")
    fig.savefig(HERE / "eye_and_examiner.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (one_group, paint_language, new_things, curves, eye_and_examiner): f()
