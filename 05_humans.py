"""Step 5: real stoppers (test days) vs the latent planner from the same start state.

Human path = 1 Hz rows from the first second on the view grid (nearest valid cell within 0.5 m and a
valid view, cover > 0) to the first HMM 'engaging' (facing the shelf) second, snapped to (cell, yaw)."""
import importlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from common import (C, DEV, FIG, MCOL, OUT, SEED, Env, Latents, cem_plan, load_env_meta, patch_cost,  # noqa: E402
                    run_episode)

AISLE = {}   # layout shelf id -> "SA" / "SB" / "SC"; the store layout and its ids are private (not in this repo)
P3 = importlib.import_module("03_plan")
SNAP_M = 0.5
S2_S3_SPLIT_Y = -0.26          # SB face spans y -0.25..1.92, SC -2.62..-0.27 (aligned layout)


def snap(env, x, y, head):
    S = env.S
    cells = np.array([[S.x[S.ci.eq(ci) & S.cj.eq(cj)].iloc[0], S.y[S.ci.eq(ci) & S.cj.eq(cj)].iloc[0]]
                      for ci, cj in env.cells])
    d = np.hypot(cells[:, 0][None] - x[:, None], cells[:, 1][None] - y[:, None])
    j = d.argmin(1)
    out = np.full(len(x), -1)
    for i, (jj, h) in enumerate(zip(j, head)):
        if d[i, jj] > SNAP_M:
            continue
        ci, cj = env.cells[jj]
        cand = np.where((S.ci == ci) & (S.cj == cj))[0]
        dy = np.abs((S.yaw.values[cand] - h + 180) % 360 - 180)
        out[i] = cand[dy.argmin()]
    return out


def path_len(env, path):
    xy = np.array([env.xy(s) for s in path])
    return float(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) > 1 else 0.0


def cells_of(env, path):
    return {(env.S.ci[s], env.S.cj[s]) for s in path}


def main():
    t0 = time.time()
    env = Env()
    lat = Latents(env)
    meta = load_env_meta()
    goals = {k: v["state"] for k, v in meta["goals"].items()}
    rows = pd.read_pickle(C.ROWS_PKL)
    R = rows[(rows.split == "test") & rows.group.isin(["st22", "st23"])].sort_values(["visit_id", "t"])
    days = R.date.nunique()

    visits = []
    for vid, d in R.groupby("visit_id", sort=False):
        head = np.degrees(np.arctan2(d.head_sin.values, d.head_cos.values)) % 360
        st = snap(env, d.x.values, d.y.values, head)
        on = (st >= 0) & (d.cover.values > 0)
        eng = np.where(d.state.values == "engaging")[0]
        if not on.any() or not len(eng):
            continue
        i0 = np.argmax(on)
        i1 = eng[eng >= i0]
        if not len(i1):
            continue
        i1 = i1[0]
        seq = [s for s in st[i0:i1 + 1] if s >= 0]
        seq = [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]
        g = d.group.iloc[0]
        shelf = "SA" if g == "st22" else ("SB" if d.y.values[i1] > S2_S3_SPLIT_Y else "SC")
        visits.append(dict(visit_id=vid, group=g, shelf=shelf, date=d.date.iloc[0], is_buyer=bool(d.is_buyer.iloc[0]),
                           start=int(seq[0]), end=int(seq[-1]), path=seq, seconds=float(d.t.values[i1] - d.t.values[i0]),
                           raw_xy=np.c_[d.x.values[i0:i1 + 1], d.y.values[i0:i1 + 1]]))
    print(f"{len(visits)} test-day stopper visits with an on-grid approach ({days} test days), {time.time() - t0:.0f}s")

    # ---- planner (patch WM CEM-MPC), cached per (start, goal)
    mp, _ = P3.load_models(lat)
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    cache = {}
    for v in visits:
        key = (v["start"], v["shelf"])
        if key not in cache:
            g = goals[v["shelf"]]
            cost = patch_cost(mp, lat, g)
            cache[key] = run_episode(env, lat, v["start"], g, lambda x: cem_plan(cost, x, rng=gen), 30)
    print(f"planned {len(cache)} unique (start, goal) pairs, {time.time() - t0:.0f}s")

    out = []
    for v in visits:
        g = goals[v["shelf"]]
        ok, steps, ppath = cache[(v["start"], v["shelf"])]
        hp_ = v["path"]
        h_steps = int(sum(env.D[a, b] for a, b in zip(hp_[:-1], hp_[1:])))
        hc, pc = cells_of(env, hp_), cells_of(env, ppath)
        raw = v["raw_xy"]
        out.append(dict(visit_id=v["visit_id"], group=v["group"], shelf=v["shelf"], date=v["date"],
                        is_buyer=v["is_buyer"], seconds=v["seconds"], start=v["start"],
                        human_states=len(hp_), human_steps=h_steps, human_len_m=path_len(env, hp_),
                        human_raw_len_m=float(np.hypot(*np.diff(raw, axis=0).T).sum()) if len(raw) > 1 else 0.0,
                        human_end_dist_to_goal=int(env.D[hp_[-1], g]), human_end_cos_goal=float(lat.cos[hp_[-1], g]),
                        planner_success=ok, planner_steps=steps, planner_len_m=path_len(env, ppath),
                        oracle_steps=int(env.D[v["start"], g]),
                        cell_jaccard=len(hc & pc) / len(hc | pc),
                        end_cell_same=(env.S.ci[hp_[-1]], env.S.cj[hp_[-1]]) == (env.S.ci[ppath[-1]], env.S.cj[ppath[-1]])))
    D = pd.DataFrame(out)
    D.to_csv(OUT / "human_vs_planner.csv", index=False)
    pd.to_pickle(dict(visits=visits, plans=cache), OUT / "human_vs_planner_paths.pkl")

    agg = {"n": ("visit_id", "size"), "buyer_share": ("is_buyer", "mean"), "seconds_med": ("seconds", "median"),
           "seconds_mean": ("seconds", "mean"), "human_steps_med": ("human_steps", "median"),
           "human_steps_mean": ("human_steps", "mean"), "human_len_m_med": ("human_len_m", "median"),
           "human_len_m_mean": ("human_len_m", "mean"), "human_raw_len_m_med": ("human_raw_len_m", "median"),
           "planner_success": ("planner_success", "mean"), "planner_steps_med": ("planner_steps", "median"),
           "planner_steps_mean": ("planner_steps", "mean"), "planner_len_m_mean": ("planner_len_m", "mean"),
           "oracle_steps_mean": ("oracle_steps", "mean"), "jaccard_med": ("cell_jaccard", "median"),
           "jaccard_mean": ("cell_jaccard", "mean"), "end_cell_same": ("end_cell_same", "mean"),
           "human_end_dist_goal_med": ("human_end_dist_to_goal", "median")}
    T = pd.concat([D.groupby("shelf").agg(**agg), D.assign(shelf="all").groupby("shelf").agg(**agg)])
    T.to_csv(OUT / "human_vs_planner_summary.csv")
    print(T.round(2).T.to_string())

    # ---- figure: 6 examples on the floor plan
    _, polys, _ = C.hp.load_layout()
    rng = np.random.default_rng(SEED)
    ex = []
    for shelf, n in (("SA", 2), ("SB", 2), ("SC", 2)):
        cand = [i for i, v in enumerate(visits) if v["shelf"] == shelf and len(v["path"]) >= 3]
        ex += list(rng.choice(cand, min(n, len(cand)), replace=False))
    fig, axs = plt.subplots(1, len(ex), figsize=(2.6 * len(ex), 6.2), sharey=True)
    allxy = np.c_[env.S.x, env.S.y]
    for ax, i in zip(axs, ex):
        v = visits[i]
        ok, steps, ppath = cache[(v["start"], v["shelf"])]
        for sid, p in polys.items():
            c = p.mean(0)
            if 5.0 < c[0] < 9.5 and -3.5 < c[1] < 4.0:
                hl = sid in AISLE
                ax.add_patch(Polygon(p, closed=True, fc="#e8e6df" if not hl else "#d6d3c7", ec=C.MUTED, lw=0.8))
                if hl:
                    ax.text(c[0], c[1], AISLE.get(sid, ""), ha="center", va="center", fontsize=8, color=C.INK)
        ax.scatter(allxy[:, 0], allxy[:, 1], s=6, color="#cccccc", zorder=1)
        raw = v["raw_xy"]
        ax.plot(raw[:, 0], raw[:, 1], color=C.INK, lw=1, alpha=0.5, zorder=2, label="human 1 Hz (raw)")
        for path, col, lab, off in ((v["path"], MCOL["copy"], "human (snapped)", -0.06),
                                    (ppath, MCOL["patch WM"], "planner (patch WM)", 0.06)):
            xy = np.array([env.xy(s) for s in path]) + off
            ax.plot(xy[:, 0], xy[:, 1], "-", color=col, lw=2, zorder=3, label=lab)
            yaw = np.radians(env.S.yaw.values[path])
            ax.quiver(xy[:, 0], xy[:, 1], np.cos(yaw), np.sin(yaw), color=col, scale=22, width=0.008, zorder=4)
        gx, gy = env.xy(goals[v["shelf"]])
        ax.scatter([gx], [gy], marker="*", s=180, color=MCOL["oracle"], zorder=5, label="goal view")
        sx, sy = env.xy(v["start"])
        ax.scatter([sx], [sy], marker="o", s=60, facecolor="white", edgecolor=C.INK, zorder=5, label="start")
        ax.set_title(f"{v['shelf']} stopper, {v['seconds']:.0f} s\nhuman {sum(env.D[a, b] for a, b in zip(v['path'][:-1], v['path'][1:]))} "
                     f"steps, planner {steps}{'' if ok else ' (fail)'}", fontsize=8)
        ax.set_xlim(5.6, 8.9)
        ax.set_ylim(-3.0, 3.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    axs[0].legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, -0.28), ncol=1)
    fig.suptitle("Human approach (aisle entry -> first facing second) vs latent planner from the same start state",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "comp765_human_vs_planner.png", dpi=130, bbox_inches="tight")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
