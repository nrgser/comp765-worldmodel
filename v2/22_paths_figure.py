"""v2: planned routes on the store floor plan. Six interpolation-split episodes (two per shelf, starting
9-14 shortest-path moves from the goal), seed 7, with every planner from the same start: oracle (shortest
path), greedy on true position, DINOv2 CLS, DINOv2 patch and JEPA. Patch and CLS paths come from 14_plan;
JEPA episodes are replayed with the saved seed-7 model (same planner); greedy and oracle are recomputed.
Writes outputs/figures/comp765v2_paths_on_map.png."""
import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from wm2 import DenseEnv, Goals, Latents, Planner  # noqa: E402,I001
from dense import C, FIG, OUT, hp  # noqa: E402
import common as V1  # noqa: E402

AISLE = {}   # layout shelf id -> "SA" / "SB" / "SC"; the store layout and its ids are private (not in this repo)
P14 = importlib.import_module("14_plan")
B20 = importlib.import_module("20_bounds_master")
LW = importlib.import_module("17_lewm")
SEED = 7
COL = {"oracle": "#008300", "greedy": "#121212", "CLS WM": "#eb6834", "patch WM": "#2a78d6", "LeWM": "#e3120b"}
LAB = {"oracle": "oracle (shortest path)", "greedy": "greedy, knows position", "CLS WM": "DINOv2 CLS",
       "patch WM": "DINOv2 patch", "LeWM": "JEPA"}
OFF = {"oracle": (-0.05, 0.05), "greedy": (0.05, 0.05), "CLS WM": (-0.05, -0.05), "patch WM": (0.05, -0.05), "LeWM": (0.0, 0.0)}


def oracle_path(env, goals, s, g):
    succ = np.where(goals.success[g])[0]
    tgt = succ[np.argmin(np.where(env.D[s, succ] < 0, 10 ** 6, env.D[s, succ]))]
    path = [s]
    while path[-1] != tgt:
        u = path[-1]
        path.append(int(next(v for v in env.T[u] if env.D[v, tgt] == env.D[u, tgt] - 1)))
    return path


def main():
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    eps = P14.episodes_for(env, goals, "interp", P14.N_PER_GOAL)
    paths = pd.read_pickle(OUT / "planning_paths.pkl")
    pp, pc = paths[("interp", SEED, "patch WM")], paths[("interp", SEED, "CLS WM")]
    rng = np.random.default_rng(3)
    pick = []
    for g in ("SA", "SB", "SC"):
        cand = [i for i, (s, gg) in enumerate(eps) if gg == g and 9 <= goals.dist[g][s] <= 14]
        pick += list(rng.choice(cand, 2, replace=False))
    sub = [eps[i] for i in pick]

    # JEPA replay (seed 7 model, same planner settings as 17_lewm)
    ims = LW.load_images(env)
    ck = torch.load(OUT / f"lewm_interp_s{SEED}.pt")
    enc, pred = LW.Encoder().to(V1.DEV), LW.Predictor().to(V1.DEV)
    enc.load_state_dict(ck["enc"])
    pred.load_state_dict(ck["pred"])
    enc.eval()
    pred.eval()
    Z = LW.encode_all(enc, ims)
    pl = Planner(LW.LatAdapter(Z), "vec", pred, H=16, ep_batch=64, gen=torch.Generator(device=V1.DEV).manual_seed(SEED))
    jres = pl.run(env, goals, sub, P14.MAX_STEPS)
    gres = B20.greedy_run(env, goals, sub, np.random.default_rng(0))

    _, polys, _ = hp.load_layout()
    S = env.S
    pts = S.groupby(["i", "j"]).agg(x=("x", "first"), y=("y", "first")).reset_index()
    fig, axs = plt.subplots(1, 6, figsize=(19, 8.6), sharey=True)
    for ax, i, (s, g), jr, gr in zip(axs, pick, sub, jres, gres):
        runs = {"oracle": oracle_path(env, goals, s, g), "greedy": gr["path"], "CLS WM": pc[i], "patch WM": pp[i], "LeWM": jr["path"]}
        for sid, p in polys.items():
            c = p.mean(0)
            if 4.0 < c[0] < 9.5 and -3.5 < c[1] < 4.0:
                hl = sid in AISLE
                ax.add_patch(Polygon(p, closed=True, fc="#d6d3c7" if hl else "#e8e6df", ec=C.MUTED, lw=0.8))
                if hl:
                    ax.text(*c, AISLE.get(sid, ""), ha="center", va="center", fontsize=10, fontweight="bold" if AISLE.get(sid, "") == g else "normal")
        ax.scatter(pts.x, pts.y, s=5, color="#c8c8c8", zorder=1)
        gs = goals.sets[g]
        ax.scatter(S.x[gs], S.y[gs], s=60, color="#f6d36b", alpha=0.6, zorder=1, linewidths=0)
        lines = []
        for k, path in runs.items():
            xy = np.array([env.xy(st) for st in path]) + np.array(OFF[k])
            ax.plot(xy[:, 0], xy[:, 1], "-", color=COL[k], lw=2.6 if k == "LeWM" else 1.8, alpha=0.9, zorder=3,
                    ls="--" if k in ("oracle", "greedy") else "-")
            yaw = np.radians(S.yaw_deg.values[path[-1]])
            ax.annotate("", xy=(xy[-1, 0] + 0.28 * np.cos(yaw), xy[-1, 1] + 0.28 * np.sin(yaw)), xytext=(xy[-1, 0], xy[-1, 1]),
                        arrowprops=dict(arrowstyle="-|>", color=COL[k], lw=1.6), zorder=4)
            ok = goals.success[g][path[-1]]
            n = len(path) - 1
            lines.append(f"{LAB[k]}: {n if ok else '40, failed'}{' moves' if ok else ''}")
        sx, sy = env.xy(s)
        ax.scatter([sx], [sy], s=90, facecolor="white", edgecolor="#121212", lw=1.6, zorder=5)
        ax.set_title(f"goal: facing {g}\nshortest path {int(goals.dist[g][s])} moves", fontsize=10)
        ax.set_xlabel("\n".join(lines), fontsize=8.4, loc="left", labelpad=6)
        ax.set_xlim(5.2, 8.9)
        ax.set_ylim(-3.1, 3.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [plt.Line2D([], [], color=COL[k], lw=2.4, ls="--" if k in ("oracle", "greedy") else "-", label=LAB[k]) for k in COL]
    handles += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#121212", label="start"),
                plt.Line2D([], [], marker="o", ls="", color="#f6d36b", label="goal set (facing the shelf)")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Planned routes on the store floor plan, interpolation split, seed 7: every planner from the same start "
                 "(arrow = final facing)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "comp765v2_paths_on_map.png", dpi=120)
    for (s, g), jr in zip(sub, jres):
        print(g, s, "JEPA success", jr["success"], jr["steps"])
    print("wrote", FIG / "comp765v2_paths_on_map.png")


if __name__ == "__main__":
    main()
