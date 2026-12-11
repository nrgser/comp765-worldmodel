"""v2 step 2a: dense environment, interpolation / extrapolation splits, goal sets, connectivity, and a map."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from wm2 import ACTIONS, DenseEnv, Goals, Latents, N_A, splits, transitions  # noqa: E402
from dense import C, FIG, OUT, hp, save_json  # noqa: E402

AISLE = {}   # layout shelf id -> "SA" / "SB" / "SC"; the store layout and its ids are private (not in this repo)
env = DenseEnv()
lat = Latents(env)
G = Goals(env, lat)
sp_ = splits(env)
S = env.S
meta = dict(n_states=env.n, n_points=len(env.points), zones=S.zone.value_counts().to_dict(),
            n_trans=env.n * N_A, n_moves=int(env.valid.sum()), blocked_frac=float(1 - env.valid.mean()),
            valid_per_action=dict(zip(ACTIONS, env.valid.sum(0).tolist())),
            unreachable_pairs=int((env.D < 0).sum()), extrap_y_cut=sp_["extrap_y_cut"])
for name in ("interp", "extrap"):
    m = sp_[name]
    tr, te = transitions(env, m)
    np.save(OUT / f"trans_{name}_train.npy", tr)
    np.save(OUT / f"trans_{name}_test.npy", te)
    np.save(OUT / f"test_mask_{name}.npy", m)
    meta[name] = dict(test_states=int(m.sum()), test_points=len(set(zip(S.i[m], S.j[m]))),
                      train_trans=len(tr), test_trans=len(te), test_frac=float(m.mean()))
for g in G.sets:
    d = G.dist[g]
    meta[f"goal_{g}"] = dict(goal_set=len(G.sets[g]), success_states=int(G.success[g].sum()),
                             feat_success_states=int(G.feat_success[g].sum()),
                             goal_zones=S.zone[G.sets[g]].value_counts().to_dict(), facing_deg=G.facing[g],
                             oracle_mean=float(d[np.isfinite(d) & (d > 0)].mean()), unreachable=int((~np.isfinite(d)).sum()),
                             in_extrap_block=int(sp_["extrap"][G.sets[g]].sum()))
save_json(meta, OUT / "env.json")
np.savez(OUT / "goals.npz", **{f"set_{k}": v for k, v in G.sets.items()}, **{f"succ_{k}": v for k, v in G.success.items()},
         **{f"dist_{k}": v for k, v in G.dist.items()})
for k, v in meta.items():
    print(k, v)

# ---- map: splits and goal sets
_, polys, _ = hp.load_layout()
pts = S.groupby(["i", "j"]).agg(x=("x", "first"), y=("y", "first"), n=("k", "size")).reset_index()
fig, axs = plt.subplots(1, 3, figsize=(13, 6.2), sharey=True)
for ax in axs:
    for sid, p in polys.items():
        c = p.mean(0)
        if 4.0 < c[0] < 9.5 and -3.5 < c[1] < 4.0:
            ax.add_patch(Polygon(p, closed=True, fc="#e8e6df", ec=C.MUTED, lw=0.8))
            if sid in AISLE:
                ax.text(*c, AISLE.get(sid, ""), ha="center", va="center", fontsize=9)
    ax.set_xlim(4.0, 9.0)
    ax.set_ylim(-3.0, 3.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
for ax, name, title in ((axs[0], "interp", "interpolation split"), (axs[1], "extrap", "extrapolation split")):
    m = sp_[name]
    tp = set(zip(S.i[m], S.j[m]))
    te = np.array([(i, j) in tp for i, j in zip(pts.i, pts.j)])
    ax.scatter(pts.x[~te], pts.y[~te], s=14 + pts.n[~te] * 2, color="#2a78d6", label="train points")
    ax.scatter(pts.x[te], pts.y[te], s=14 + pts.n[te] * 2, color="#eb6834", label="test points")
    ax.set_title(f"{title}: {meta[name]['test_points']} test points, {meta[name]['test_states']} test views", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
ax = axs[2]
ax.scatter(pts.x, pts.y, s=8, color="#cccccc")
for g, col in (("SA", "#1baf7a"), ("SB", "#eda100"), ("SC", "#e87ba4")):
    gs = G.sets[g]
    ax.scatter(S.x[gs], S.y[gs], s=40, color=col, label=f"goal set {g} ({len(gs)} views)")
    f = np.radians(G.facing[g])
    ax.quiver(S.x[gs], S.y[gs], np.cos(f), np.sin(f), color=col, scale=30, width=0.006)
ax.set_title("goal sets: stopper position, facing the shelf", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle(f"Dense grid: {env.n} views at {len(env.points)} points (0.25 m x 16 yaws), a single store pilot aisle",
             fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "comp765v2_env.png", dpi=120)
print("wrote", FIG / "comp765v2_env.png")
