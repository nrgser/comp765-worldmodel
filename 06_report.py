"""Step 6: comp765_wm.md. Redraws the planning panels with Wilson 95% CIs and builds every table from the CSVs."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import C, FIG, HERE, MCOL, OUT, REPORT, load_env_meta  # noqa: E402

COL = {"deepgaze": "#2a78d6", "lerf": "#eb6834", "random": "#1baf7a"}
LAB = {"deepgaze": "DeepGaze", "lerf": "LERF (goal category)", "random": "random-k (control)"}


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def pct_ci(s):
    lo, hi = wilson(s.sum(), len(s))
    return f"{100 * s.mean():.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


meta = load_env_meta()
E = pd.read_csv(OUT / "planning_episodes.csv")
R = pd.read_csv(OUT / "rollout_metrics.csv")
TK = pd.read_csv(OUT / "topk_rollout_metrics.csv")
TP = pd.read_csv(OUT / "topk_planning.csv")
TP["rank_g"] = TP["rank"].where(~TP["rank"].str.startswith("lerf"), "lerf")
HV = pd.read_csv(OUT / "human_vs_planner.csv")
rows = pd.read_pickle(C.ROWS_PKL)
test_days = sorted(rows.loc[rows.split == "test", "date"].unique())

# ---------------------------------------------------------------- figure 2 redraw (with CIs)
order = ["oracle", "patch WM", "CLS WM", "random walk"]
goals = list(meta["goals"])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
w = 0.2
for j, m in enumerate(order):
    xs = np.arange(len(goals)) + (j - 1.5) * w
    sr, lo, hi, st = [], [], [], []
    for g in goals:
        d = E[(E.goal == g) & (E.method == m)]
        a, b = wilson(d.success.sum(), len(d))
        sr.append(100 * d.success.mean())
        lo.append(max(0.0, 100 * (d.success.mean() - a)))
        hi.append(max(0.0, 100 * (b - d.success.mean())))
        st.append(d.steps[d.success].mean())
    axs[0].bar(xs, sr, w * 0.9, color=MCOL[m], label=m, yerr=[lo, hi], error_kw=dict(ecolor=C.INK, lw=1, capsize=2))
    axs[1].bar(xs, st, w * 0.9, color=MCOL[m], label=m)
for ax, t in zip(axs, ("success rate (%), Wilson 95% CI", "steps to goal (successful episodes, mean)")):
    ax.set_xticks(range(len(goals)))
    ax.set_xticklabels([f"goal: facing {g}" for g in goals])
    ax.set_title(t, fontsize=10)
    C.style(ax)
axs[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.suptitle("CEM-MPC in DINOv2 latent space: horizon 8, 100 random starts per goal, max 30 steps", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "comp765_planning_success.png", dpi=130, bbox_inches="tight")

# ---------------------------------------------------------------- figure 3 redraw (planning panel with CIs)
KS = (4, 16, 64, 256)
full_e = TK[TK["rank"] == "all"]
full_p = TP[TP["rank"] == "all"]
fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
for rank, col, lab in (("deepgaze", COL["deepgaze"], "DeepGaze"), ("lerf_query_a", COL["lerf"], "LERF query A"),
                       ("lerf_query_b", "#e87ba4", "LERF query B"), ("random", COL["random"], "random-k (control)")):
    d = pd.concat([TK[TK["rank"] == rank], full_e])
    for ax, step in ((axs[0], 1), (axs[1], 5)):
        q = d[d.step == step].sort_values("k")
        ax.plot(q.k, q.mse, "-o", color=col, lw=2, ms=6, label=lab)
for i, rank in enumerate(("deepgaze", "lerf", "random")):
    d = pd.concat([TP[TP.rank_g == rank], full_p])
    g = d.groupby("k").success.agg(["sum", "size", "mean"]).sort_index()
    lo, hi = wilson(g["sum"].values, g["size"].values)
    x = g.index.values * (1 + 0.06 * (i - 1))           # small dodge so the CI bars don't overlap
    axs[2].errorbar(x, 100 * g["mean"], yerr=[np.clip(100 * (g["mean"] - lo), 0, None), np.clip(100 * (hi - g["mean"]), 0, None)], fmt="-o", color=COL[rank],
                    lw=2, ms=6, capsize=2, label=LAB[rank])
n_tp = int(full_p.shape[0])
for ax, t in zip(axs, ("test patch MSE, 1-step", "test patch MSE, 5-step rollout",
                       f"planning success (%), {n_tp} episodes per point, 95% CI")):
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("k = input patch tokens kept (of 256)")
    ax.set_title(t, fontsize=10)
    C.style(ax)
axs[0].legend(frameon=False, fontsize=8)
axs[2].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "comp765_tokens_vs_k.png", dpi=130)

# ---------------------------------------------------------------- tables
T = R[R.split == "test"]


def roll_tab():
    out = ["| model | patch MSE 1 / 3 / 5 | retrieval top-1 1 / 3 / 5 | CLS cos 1 / 3 / 5 |", "|---|---|---|---|"]
    for m in ("copy", "nearest nbr", "patch WM", "CLS WM"):
        p, c = T[(T.model == m) & (T.space == "patch")], T[(T.model == m) & (T.space == "cls")]
        f = lambda d, col: " / ".join(f"{d.set_index('step')[col].get(s, np.nan):.2f}" for s in (1, 3, 5)) if len(d) else "–"  # noqa: E731
        top = f(p, "top1") if len(p) else f(c, "top1") + " (by CLS)"
        out.append(f"| {m} | {f(p, 'mse')} | {top} | {f(c, 'cos')} |")
    return "\n".join(out)


def plan_tab():
    out = ["| method | SA | SB | SC | pooled (n=300) | start in test cell | steps (success, mean / median) | oracle steps for the same starts |",
           "|---|---|---|---|---|---|---|---|"]
    for m in order:
        d = E[E.method == m]
        s = d[d.success]
        out.append(f"| {m} | " + " | ".join(f"{100 * d[d.goal == g].success.mean():.0f}%" for g in goals)
                   + f" | {pct_ci(d.success)} | {100 * d[d.start_test_cell].success.mean():.0f}% "
                   f"(n={d.start_test_cell.sum()}) | {s.steps.mean():.1f} / {s.steps.median():.0f} | {s.oracle_steps.mean():.1f} |")
    return "\n".join(out)


def topk_tab():
    out = ["| ranking | k | MSE 1-step | MSE 5-step | top-1 1-step | planning success |", "|---|---|---|---|---|---|"]
    e = TK.set_index(["rank", "k", "step"])
    for rank, k in [("all", 256)] + [(r, k) for r in ("deepgaze", "lerf_query_a", "lerf_query_b", "random") for k in (64, 16, 4)]:
        rg = "lerf" if rank.startswith("lerf") else rank
        p = TP[(TP.rank_g == rg) & (TP.k == k)]
        ps = pct_ci(p.success) if rank != "lerf_query_b" else "(pooled with LERF query A: goal category)"
        if rank == "lerf_query_a":
            ps += " (LERF, goal category)"
        out.append(f"| {rank} | {k} | {e.loc[(rank, k, 1), 'mse']:.3f} | {e.loc[(rank, k, 5), 'mse']:.3f} | "
                   f"{e.loc[(rank, k, 1), 'top1']:.2f} | {ps} |")
    return "\n".join(out)


def human_tab():
    out = ["| shelf | visits | buyer share | approach s, median / mean | human grid steps, median / mean | "
           "human path m, median / mean | planner success | steps where the planner succeeded: planner vs human, median / mean | oracle steps, mean | "
           "cell Jaccard, median / mean | same end cell |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sh, d in list(HV.groupby("shelf")) + [("all", HV)]:
        ok = d[d.planner_success]
        out.append(f"| {sh} | {len(d)} | {100 * d.is_buyer.mean():.0f}% | {d.seconds.median():.0f} / {d.seconds.mean():.1f} | "
                   f"{d.human_steps.median():.0f} / {d.human_steps.mean():.1f} | {d.human_len_m.median():.1f} / "
                   f"{d.human_len_m.mean():.1f} | {100 * d.planner_success.mean():.0f}% | {ok.planner_steps.median():.0f} / "
                   f"{ok.planner_steps.mean():.1f} vs human {ok.human_steps.median():.0f} / {ok.human_steps.mean():.1f} | {d.oracle_steps.mean():.1f} | {d.cell_jaccard.median():.2f} / "
                   f"{d.cell_jaccard.mean():.2f} | {100 * d.end_cell_same.mean():.0f}% |")
    return "\n".join(out)


def pooled(m):
    return E[E.method == m].success


H_DAYS = HV.date.nunique()
g = meta["goals"]
narr = (HERE / "narrative.md").read_text() if (HERE / "narrative.md").exists() else ""
md = f"""# COMP 765: a DINO-WM-style latent world model of a store aisle, used for planning

**Location:** a single store, the SA / SB / SC NeRF pilot aisle (zones 1–3), a single store.
**Environment:** {meta['n_states']} valid NeRF views (states) over {meta['n_cells']} cells of 0.5 m. These are the
primary, valid renders of the Step 3 index; `salience_views.valid` is the bad-view mask. There are 6 actions and
{meta['n_trans']} transitions, of which {meta['n_valid_moves']} move the agent and the rest are blocked moves that
stay in place.
**Humans:** {len(HV)} stopper visits (SA: {(HV.shelf == 'SA').sum()}, SB: {(HV.shelf == 'SB').sum()},
SC: {(HV.shelf == 'SC').sum()}) on {H_DAYS} test days. The test days come from the world-model Step 4 day split,
which lies inside the HMM window (data dates; the test days run {test_days[0]} → {test_days[-1]}).
Cleaning: staff excluded, trading hours only, visits up to 3 h. This reuses the HMM pipeline's decoded 1 Hz rows
and their held-out days, so the human paths match the "facing" phase used elsewhere.
**Code:** `worldmodel/comp765_wm/01_env.py` … `06_report.py`. Outputs are in
`store layout/data/processed/worldmodel/comp765/` and the figures are `outputs/figures/comp765_*.png`.
The total compute was about 2.5 h on one RTX A5000, because planning and the top-k sweep shared the GPU.

{narr}

## 1. Setup

**States and observations.** A state is a (cell, yaw) NeRF render (640×480, 90° HFOV, eye height 1.6 m).
The observation is the frozen DINOv2 ViT-S/14 encoding of that render: 256 patch tokens × 384, plus the CLS,
taken from `view_features.npz`. Tokens are standardised per channel.

**Actions.** forward / back / left / right move one cell (0.5 m) relative to the yaw; at diagonal yaws the move
is diagonal. turn+45 and turn−45 rotate in place. If the target view is not a valid state, the move is blocked
and s′ = s, like bumping into a shelf. The graph is strongly connected: every state can reach every goal.

**Split.** 80/20 by start cell, with seed 7: {meta['n_cells'] - len(meta['test_cells'])} train cells
({meta['n_train_trans']} transitions) and {len(meta['test_cells'])} test cells ({meta['n_test_trans']}
transitions, {meta['n_test_states']} start states).

**Goals.** In front of each shelf face, the facing view with the largest LERF share of the shelf's product
category (the `task_*_60` column):
SA → `{g['SA']['view']}` (query_a); SB → `{g['SB']['view']}` (query_b); SC → `{g['SC']['view']}` (query_b).
See `outputs/figures/comp765_goals.png`. The query_a / query_b labels are user-supplied and the floor plan has no
category labels, so they are unverified. Success means reaching the goal state, or a state whose real CLS cosine
to the goal is ≥ 0.9. Only {g['SA']['n_states_cos_ge_0_9']}, {g['SB']['n_states_cos_ge_0_9']} and
{g['SC']['n_states_cos_ge_0_9']} other states pass the cosine test, so in practice success means reaching the goal
view or one of its immediate twins.

### Model (diagram, described)

```
 current render ──► DINOv2 ViT-S/14 (frozen) ──► 256 patch tokens z_t (384-d)
                                                   │ keep k of 256 (all / DeepGaze / LERF / random)
                                                   ▼
            Linear 384→192 + positional emb of each kept patch
   [ k input tokens | action token (Embedding 6→192) | 256 query tokens (learned pos) ]
                                                   ▼
                 Transformer encoder: 4 layers, 4 heads, d=192, pre-norm, dropout 0.1
                                                   ▼
               query outputs ─► LayerNorm ─► Linear 192→384 ─► ẑ_t+1 (all 256 tokens)
 Loss: MSE(ẑ_t+1, z_t+1) in standardised DINOv2 feature space; encoder never updated.
 Rollout: ẑ_t+1 is fed back as the input (no teacher forcing); with k<256 the kept patch
          positions are those chosen on the real start view.
 CLS variant: c_t+1 = c_t + MLP([c_t, onehot(a)]), 2×512 GELU.
 Planner: CEM over discrete action sequences (H=8, population 128, 4 iterations, 16 elites),
          cost = min over the horizon of the distance to the goal latent (patch MSE, or 1 − CLS cosine)
          + 0.002·t; execute the first action in the real grid, observe, replan.
```

Training uses 4000 AdamW steps (batch 64, one-cycle LR 3e-4) for the patch model, about 3 min. The CLS MLP
uses 4000 steps at LR 1e-3, a few seconds. For planning, the patch model runs in fp16 with population 128 / 4
iterations; this was reduced from 256 / 5 so the 300-episode run fit in about an hour.

## 2. Multi-step prediction (test cells, no teacher forcing)

![rollout error](../../outputs/figures/comp765_rollout_error.png)

{roll_tab()}

The table covers 50 test start states × 20 random 5-action sequences. About 31% of random actions are blocked,
so copy-current is correct on those steps; this is why copy's 1-step retrieval is 0.31 and not 0. Nearest
neighbour looks up the training transition with the same action whose start view is nearest by CLS cosine.

## 3. Planning

![planning success](../../outputs/figures/comp765_planning_success.png)

{plan_tab()}

## 4. Attention-selected input tokens

![tokens vs k](../../outputs/figures/comp765_tokens_vs_k.png)

{topk_tab()}

Planning success per (ranking, k) is measured on the first 15 of the Section 3 starts per goal (45 episodes),
so the 95% CIs are about ±14 points. For the LERF ranking, the SA goal uses query_a relevancy and the SB / SC
goals use query_b relevancy.

## 5. Humans vs the planner

![human vs planner](../../outputs/figures/comp765_human_vs_planner.png)

{human_tab()}

How these are measured:

- **Human path.** The path starts at the first 1 Hz second on the view grid (within 0.5 m of a valid cell, with a
  valid view) and ends at the first HMM "engaging" (facing) second. Each second is snapped to the nearest cell,
  then to the valid yaw nearest the head direction. Consecutive repeats are collapsed.
- **Human grid steps** add up the oracle hops between consecutive snapped states, because 1 Hz samples can skip
  cells. Head-direction jitter adds turn steps.
- **The planner** is the patch-WM CEM-MPC from the same start state, run to the goal view of the shelf the person
  stopped at. For SB / SC the goal is chosen by the y of their first facing second.
- **Jaccard** is the overlap of the sets of cells visited.
- **Caveat on the endpoint.** The human endpoint is wherever they first faced the shelf, not the planner's single
  goal view, so humans and the planner are not required to end in the same place.

## Limitations

- **Static scene, tiny world.** The 218 states are fixed NeRF renders of one aisle, with no people, no
  restocking and no lighting change. 14 of the 34 cells are missing some yaws, so the action graph has dead ends,
  and blocked moves make up 31% of transitions. With about 1k training transitions the patch transformer lowers
  feature error but does not "imagine" unseen views: on held-out cells its nearest-view retrieval is no better
  than copy-current.
- **Train and test share targets.** The split is by start cell, but s′ for a test transition is often a view in a
  training cell. Planning starts are drawn from all states, and success from test-cell starts is reported
  separately.
- **NeRF fingerprint between zones.** The renders come from three NeRFs (zones 1–3), and DINOv2 identifies which
  NeRF rendered a view (twin pair-ID probe 0.98; `step3b_invariance.md`). Latent distance therefore partly encodes
  "which NeRF / which part of the aisle" rather than visual content, which makes goal-reaching easier than it would
  be with real photos. The goal views for SA and SB come from zone 1 and the SC goal from zone 2. The
  CCA-invariant features from Step 3b were not used here, because they are CLS-only.
- **The goal is a single view.** "Facing SA" is one render chosen by LERF query A share, while humans "face" the
  shelf from anywhere along it. The category labels (query_a / query_b) are user-given and unverified.
- **Human snapping.** 1 Hz positions are snapped to 0.5 m cells and 45° yaws. Tracker noise and head jitter
  inflate human step counts, and the layout alignment (an unconstrained 6-DOF affine, a known open issue) may carry
  slight shear relative to the render grid.
- **Small samples.** There are 100 starts per goal, and 45 episodes per (ranking, k) in the top-k sweep, so read
  the CIs, not the point values.
"""
REPORT.write_text(md)
print(f"wrote {REPORT}")
