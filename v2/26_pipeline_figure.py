"""Paper-style methodology figure for the aisle world model (both encoder variants, predictor, CEM planner).
Writes outputs/figures/comp765_pipeline.png and .pdf."""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402
from PIL import Image  # noqa: E402

from dense import FIG, OUT  # noqa: E402

SP = os.environ.get("DECKIMG_DIR", "deckimg") + ""
cache = sorted((OUT / "video_cache").glob("zone2_*.png"), key=lambda p: p.stat().st_mtime)
cur = np.asarray(Image.open(f"{SP}/view_start.png"))
goal = np.asarray(Image.open(f"{SP}/view_goal.png"))
nxt = np.asarray(Image.open(cache[8]))[22:316]

INK, SLATE, RED, MUTE = "#121212", "#2e6f8e", "#e3120b", "#5b6670"
fig = plt.figure(figsize=(14, 4.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 140)
ax.set_ylim(0, 49)
ax.axis("off")


def img(x, y, w, h, im, stack=0, edge=INK):
    for k in range(stack, -1, -1):
        ia = fig.add_axes([(x + 1.2 * k) / 140, (y - 1.2 * k) / 49, w / 140, h / 49])
        ia.imshow(im, aspect="auto")
        ia.set_xticks([])
        ia.set_yticks([])
        for s in ia.spines.values():
            s.set_color(edge)
            s.set_linewidth(1.2)


def box(x, y, w, h, text, sub=None, ec=INK, fc="#ffffff", ls="-", lw=1.6, fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", ec=ec, fc=fc, ls=ls, lw=lw))
    ax.text(x + w / 2, y + h / 2 + (1.1 if sub else 0), text, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.6, sub, ha="center", va="center", fontsize=8.5, color=MUTE)


def arrow(p, q, color=INK, ls="-", rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=6))


def math(x, y, s, fs=10.5, color=INK, ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color)


# input view
img(2.0, 17.5, 15, 12, cur, stack=2)
math(10.5, 32.5, "current view $o_t$", fs=10)
math(10.5, 30.6, "(224×224×3 NeRF render)", fs=8.5, color=MUTE)

# two encoder variants
ax.plot([18.6, 21], [23.5, 23.5], color=INK, lw=1.4)
ax.plot([21, 21], [15.5, 33.5], color=INK, lw=1.4)
arrow((21, 33.5), (25, 33.5))
arrow((21, 15.5), (25, 15.5))
box(25.3, 29.5, 20, 8, "DINOv2 ViT-S/14", "frozen (DINO-WM)", ec=SLATE, ls="--", lw=2)
box(25.3, 11.5, 20, 8, "ViT-Tiny + projector", "trained (LeWM-style JEPA)", ec=RED, lw=2.2)
math(35.3, 24.5, "or", fs=10, color=MUTE)
math(52, 38.5, r"$z_t \in \mathbb{R}^{256\times384}$", fs=10, color=SLATE)
math(50.5, 14.0, r"$z_t \in \mathbb{R}^{192}$", fs=10, color=RED)
arrow((45.8, 33.5), (55.2, 25.6), color=SLATE)
arrow((45.8, 15.5), (55.2, 22.4), color=RED)
ax.add_patch(Circle((57.5, 24), 2.6, fc="#eef3f6", ec=INK, lw=1.4))
math(57.5, 24, "$z_t$", fs=11)

# action input
ax.add_patch(FancyBboxPatch((46.0, 2.2), 24, 5.4, boxstyle="round,pad=0.3,rounding_size=2.6", fc="#fde2e0", ec=RED, lw=1.3))
math(58, 5.9, "action $a_t$ (one of 6)", fs=10)
math(58, 3.6, "fwd · back · left · right · turn ±22.5°", fs=7.8, color=MUTE)
arrow((70.3, 5.6), (71.8, 11.8))

# predictor (trapezoid)
ax.add_patch(Polygon([[68, 13], [68, 35], [80, 39], [80, 9]], closed=True, fc="#fff4d6", ec="#b78a00", lw=1.6))
ax.text(74, 24, "Predictor", ha="center", va="center", fontsize=11.5, fontweight="bold", rotation=90)
ax.text(77.4, 24, "action-conditioned transformer", ha="center", va="center", fontsize=8, color=MUTE, rotation=90)
arrow((60.1, 24), (67.8, 24))
math(85.5, 27.2, r"$\hat z_{t+1}$", fs=11)
arrow((80.2, 24), (91.7, 24))
ax.plot([84.0, 84.0, 63.2, 63.2], [29.0, 42.5, 42.5, 28.0], color=MUTE, lw=1.2, ls="--")
arrow((63.2, 28.6), (63.2, 25.0), color=MUTE, ls="--", lw=1.2)
math(73.6, 44.3, "feed $\\hat z_{t+1}$ back in: imagine up to 16 moves", fs=8.5, color=MUTE)

# goal
img(90.5, 37.2, 11, 9, goal)
math(97.0, 35.6, "goal view $o_g$ → same encoder → $z_g$", fs=8.5, color=MUTE)
arrow((96.6, 34.4), (96.5, 30.2))

# planner
ax.add_patch(Circle((96.5, 24), 5.6, fc="#e3f1e5", ec="#1a7f37", lw=1.6))
math(96.5, 25.2, "CEM", fs=11)
math(96.5, 22.6, "planner", fs=10)
math(96.5, 14.6, r"cost $=\min_{k\leq16}\,d(\hat z_{t+k}, z_g)$", fs=9)
math(96.5, 12.4, "128 plans × 16 moves, 4 rounds", fs=8, color=MUTE)

# act in the world
ax.add_patch(FancyBboxPatch((106.5, 19.5), 3.6, 9, boxstyle="round,pad=0.2,rounding_size=0.8", fc="#e6eef9", ec=SLATE, lw=1.4))
ax.text(108.3, 24, "first action $a_t^{*}$", rotation=90, ha="center", va="center", fontsize=8.8)
arrow((102.2, 24), (106.3, 24))
arrow((110.4, 24), (114.6, 24))
box(114.8, 19.5, 9.4, 9, "grid", "NeRF world", fs=10)
arrow((124.6, 24), (126.6, 24))
img(126.8, 18.5, 11.5, 11, nxt)
math(132.5, 31.5, "next view $o_{t+1}$", fs=10)
ax.plot([132.5, 132.5, 10.5, 10.5], [18, 0.9, 0.9, 10], color=MUTE, lw=1.2, ls="--")
arrow((10.5, 9.5), (10.5, 13.6), color=MUTE, ls="--", lw=1.2)
math(100, 1.9, "replan from the new view (model-predictive control)", fs=8.5, color=MUTE)
fig.savefig(FIG / "comp765_pipeline.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(FIG / "comp765_pipeline.pdf", bbox_inches="tight", facecolor="white")
print("wrote", FIG / "comp765_pipeline.png")
