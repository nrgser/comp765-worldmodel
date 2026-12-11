"""v2: environment figure with one planning episode (report Figure 1 replacement).

Left: the pilot aisle (SA, SB, SC), every valid lattice point (dot size = number of valid headings there), the
goal set of the episode's shelf, and the route the JEPA planner took (seed 7, interpolation split; the same episode
as comp765v2_planner_walkthrough_ep2.mp4, replayed by 23_planner_video.episode). Numbered markers on the route match
the observation tiles on the right: the 224x224 NeRF render the agent sees at that step, with the action it takes next.

  python 38_env_example_figure.py [--episode 2] [--tiles 6]
Writes outputs/figures/comp765v2_env_example.png (and copies it to the report's figures/ folder)."""
import argparse
import importlib
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

from wm2 import ACTIONS, N_A, DenseEnv, Goals, Latents  # noqa: E402,I001
from dense import C, FIG, RENDER_DIR, hp  # noqa: E402

AISLE = {}   # layout shelf id -> "SA" / "SB" / "SC"; the store layout and its ids are private (not in this repo)
F23 = importlib.import_module("23_planner_video")
REPORT_FIG = Path(__file__).resolve().parents[1] / "report" / "figures"
ROUTE, GOAL, START = "#e3120b", "#f6d36b", "#121212"
NICE = {"forward": "forward", "back": "back", "left": "step left", "right": "step right",
        "turn+22.5": "turn left 22.5\u00b0", "turn-22.5": "turn right 22.5\u00b0"}


def action_between(env, u, v):
    """The action that took state u to v (first match); 'blocked' when the state did not change."""
    if u == v:
        return "blocked"
    a = next(a for a in range(N_A) if env.T[u, a] == v)
    return NICE.get(ACTIONS[a], ACTIONS[a])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=2)
    ap.add_argument("--tiles", type=int, default=6)
    a = ap.parse_args()
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    s0, g, path, _, _, _ = F23.episode(env, goals, lat, a.episode)
    S = env.S
    ok = bool(goals.success[g][path[-1]])
    acts = [action_between(env, u, v) for u, v in zip(path[:-1], path[1:])] + ["goal reached" if ok else "end"]
    steps = np.unique(np.round(np.linspace(0, len(path) - 1, a.tiles)).astype(int))

    fig = plt.figure(figsize=(7.0, 3.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.62, 1.38], wspace=0.03)
    ax = fig.add_subplot(gs[0])
    _, polys, _ = hp.load_layout()
    for sid, p in polys.items():
        c = p.mean(0)
        if 4.0 < c[0] < 9.5 and -3.5 < c[1] < 4.0:
            hl = sid in AISLE
            ax.add_patch(Polygon(p, closed=True, fc="#d6d3c7" if hl else "#e8e6df", ec=C.MUTED, lw=0.7))
            if hl:
                ax.text(*c, AISLE.get(sid, ""), ha="center", va="center", fontsize=8,
                        fontweight="bold" if AISLE.get(sid, "") == g else "normal")
    pts = S.groupby(["i", "j"]).agg(x=("x", "first"), y=("y", "first"), n=("k", "size")).reset_index()
    ax.scatter(pts.x, pts.y, s=1.2 + 0.9 * pts.n, color="#b9b9b9", zorder=1, linewidths=0)
    gset = goals.sets[g]
    ax.scatter(S.x[gset], S.y[gset], s=34, color=GOAL, alpha=0.75, zorder=2, linewidths=0)
    xy = np.array([env.xy(st) for st in path])
    ax.plot(xy[:, 0], xy[:, 1], "-", color=ROUTE, lw=1.8, zorder=3)
    for st, (x, y) in zip(path, xy):   # facing at every step
        yaw = np.radians(S.yaw_deg.values[st])
        ax.plot([x, x + 0.13 * np.cos(yaw)], [y, y + 0.13 * np.sin(yaw)], color=ROUTE, lw=0.9, zorder=3)
    yaw = np.radians(S.yaw_deg.values[path[-1]])
    ax.annotate("", xy=(xy[-1, 0] + 0.32 * np.cos(yaw), xy[-1, 1] + 0.32 * np.sin(yaw)), xytext=tuple(xy[-1]),
                arrowprops=dict(arrowstyle="-|>", color=ROUTE, lw=1.4), zorder=4)
    ax.scatter(*xy[0], s=46, facecolor="white", edgecolor=START, lw=1.3, zorder=5)
    for n, k in enumerate(steps, 1):
        dx = 0.22 if n % 2 else -0.22
        ax.text(xy[k, 0] + dx, xy[k, 1], str(n), fontsize=7, ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=ROUTE, lw=0.8))
    ax.set_xlim(5.3, 8.75)
    ax.set_ylim(-3.05, 3.55)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_color("#cccccc")
    handles = [plt.Line2D([], [], marker="o", ls="", color="#b9b9b9", ms=4, label="valid lattice point"),
               plt.Line2D([], [], marker="o", ls="", color=GOAL, ms=5, label=f"goal set (facing {g})"),
               plt.Line2D([], [], marker="o", ls="", mfc="white", mec=START, ms=5, label="start"),
               plt.Line2D([], [], color=ROUTE, lw=1.8, label="planned route")]
    ax.legend(handles=handles, loc="upper center", fontsize=5.8, frameon=False, ncol=2, columnspacing=0.6,
              handletextpad=0.2, bbox_to_anchor=(0.5, 0.0), borderaxespad=0.2)

    cols = 3
    rows = int(np.ceil(len(steps) / cols))
    sub = gs[1].subgridspec(rows, cols, wspace=0.04, hspace=0.16)
    for n, k in enumerate(steps):
        axi = fig.add_subplot(sub[n // cols, n % cols])
        axi.imshow(Image.open(RENDER_DIR / f"{S.view.values[path[k]]}.png").convert("RGB"))
        axi.set_xticks([])
        axi.set_yticks([])
        for sp_ in axi.spines.values():
            sp_.set_color(ROUTE)
            sp_.set_linewidth(0.8)
        axi.set_title(f"({n + 1}) t = {k}: {acts[k]}", fontsize=7, pad=2, loc="left")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.11)
    out = FIG / "comp765v2_env_example.png"
    fig.savefig(out, dpi=220)
    REPORT_FIG.mkdir(exist_ok=True)
    shutil.copy(out, REPORT_FIG / out.name)
    print(f"goal {g}, start {s0}, {len(path) - 1} steps, success {ok}, shortest {int(goals.dist[g][s0])}; "
          f"blocked steps {acts.count('blocked')}")
    print("wrote", out, "and", REPORT_FIG / out.name)


if __name__ == "__main__":
    main()
