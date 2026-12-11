"""Step 1: grid environment, transitions, train/test cell split, goal views."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from common import (ACTIONS, C, FIG, GOAL_SPEC, OUT, SEED, Env, Latents, N_A, save_json)  # noqa: E402

env = Env()
lat = Latents(env)
S = env.S
print(f"states {env.n}, cells {len(env.cells)}, zones {S.zone.value_counts().to_dict()}")

# ---- transitions (blocked moves are self-loops)
trans = np.array([(s, a, env.T[s, a]) for s in range(env.n) for a in range(N_A)])
print(f"transitions {len(trans)}, of which valid moves {env.valid.sum()} ({env.valid.mean():.0%}); "
      f"valid per action: {dict(zip(ACTIONS, env.valid.sum(0).tolist()))}")

# ---- connectivity
reach = env.D >= 0
comp = {}
for s in range(env.n):
    comp.setdefault(tuple(np.where(reach[s] & reach[:, s])[0][:1]), []).append(s)
sizes = sorted((len(v) for v in comp.values()), reverse=True)
print(f"strongly connected components (sizes): {sizes[:10]}{' ...' if len(sizes) > 10 else ''}")

# ---- 80/20 split by start cell
rng = np.random.default_rng(SEED)
cells = np.array(env.cells)
perm = rng.permutation(len(cells))
n_test = int(round(0.2 * len(cells)))
test_cells = {tuple(c) for c in cells[perm[:n_test]]}
is_test = np.array([(ci, cj) in test_cells for ci, cj in zip(S.ci, S.cj)])
tr_mask = ~is_test[trans[:, 0]]
np.save(OUT / "trans_train.npy", trans[tr_mask])
np.save(OUT / "trans_test.npy", trans[~tr_mask])
print(f"split by cell: train {len(cells) - n_test} cells / {tr_mask.sum()} transitions, "
      f"test {n_test} cells / {(~tr_mask).sum()} transitions ({is_test.sum()} test start states)")

# ---- goals: facing view in front of each shelf face with the highest LERF task share
sv = pd.read_csv(C.SAL_VIEWS_CSV).set_index("view")
_, polys, heights = C.hp.load_layout()
goals = {}
for shelf, (key, yaw, cat) in GOAL_SPEC.items():
    T = C.hp.Target(key, polys, heights)
    al, off, _ = T.coords(S.x.values, S.y.values)
    cand = S[(S.yaw == int(yaw)) & (off > 0) & (off < 1.2) & (al >= 0) & (al <= T.L)].copy()
    cand["task"] = sv.loc[cand.view, f"task_{cat}_60"].values
    g = int(cand.task.idxmax())
    n_close = int((lat.cos[:, g] >= 0.9).sum() - 1)
    goals[shelf] = dict(state=g, view=env.name(g), x=float(S.x[g]), y=float(S.y[g]), yaw=int(S.yaw[g]),
                        category=cat, task_share=float(cand.task.max()), n_candidates=len(cand),
                        n_states_cos_ge_0_9=n_close, n_reachable_to=int((env.D[:, g] >= 0).sum() - 1))
    print(f"goal {shelf}: {goals[shelf]}")

meta = dict(n_states=env.n, n_cells=len(env.cells), n_trans=len(trans), n_valid_moves=int(env.valid.sum()),
            valid_per_action=dict(zip(ACTIONS, env.valid.sum(0).tolist())), scc_sizes=sizes,
            test_cells=sorted([list(map(int, c)) for c in test_cells]), n_test_states=int(is_test.sum()),
            n_train_trans=int(tr_mask.sum()), n_test_trans=int((~tr_mask).sum()), goals=goals,
            is_test=is_test.tolist(), mean_oracle_dist=float(env.D[env.D > 0].mean()))
save_json(meta, OUT / "env.json")

# ---- goal render check
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, (shelf, g) in zip(axs, goals.items()):
    ax.imshow(Image.open(C.RENDER_DIR / f"{g['view']}.png"))
    ax.set_title(f"goal {shelf}: {g['view']}\n({g['category']} share {g['task_share']:.2f})", fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(FIG / "comp765_goals.png", dpi=110)
print(f"wrote {OUT / 'env.json'}, {FIG / 'comp765_goals.png'}")
