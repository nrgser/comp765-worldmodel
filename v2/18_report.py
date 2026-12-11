"""v2 step 7: tables and figures for the v2 report, with v1 numbers side by side.

Writes worldmodel/comp765_wm/v2/v2_tables.md (tables, generated) and the comp765v2_* figures, then appends
the v2 section (v2_narrative.md + tables) to comp765_wm.md between <!-- v2 --> markers. Missing inputs
(e.g. the strict split before it finishes) are skipped with a note."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dense import C, FIG, HERE, OLD_OUT, OUT  # noqa: E402
from wm2 import wilson  # noqa: E402

REPORT = HERE.parent / "comp765_wm.md"
COL = {"patch WM": "#2a78d6", "CLS WM": "#eb6834", "LeWM": "#6250d6", "copy": "#1baf7a", "nearest nbr": "#eda100",
       "random walk": "#e87ba4", "oracle": "#008300", "deepgaze": "#2a78d6", "lerf": "#eb6834", "random": "#1baf7a"}
SPLITS = [("interp", "interpolation"), ("interp_strict", "strict interpolation"), ("extrap", "extrapolation")]


def rd(p):
    return pd.read_csv(p) if p.exists() else None


def pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def ms(v, scale=100, fmt="{:.0f}"):
    """mean ± sd over seeds."""
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return "–"
    if len(v) == 1:
        return fmt.format(scale * v[0])
    return f"{fmt.format(scale * v.mean())} ± {fmt.format(scale * v.std(ddof=1))}"


def ci(s):
    s = np.asarray(s, bool)
    lo, hi = wilson(s.sum(), len(s))
    return f"{100 * s.mean():.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


# ================================================================ load
R = rd(OUT / "rollout_metrics.csv")
L = rd(OUT / "lewm_rollout.csv")
P = rd(OUT / "planning_episodes.csv")
LP = rd(OUT / "lewm_planning.csv")
TK, TP = rd(OUT / "topk_rollout.csv"), rd(OUT / "topk_planning.csv")
H = json.loads((OUT / "humans_v2.json").read_text())
env = json.loads((OUT / "env.json").read_text())
rend = json.loads((OUT / "render_summary.json").read_text())
fchk = json.loads((OUT / "features_check.json").read_text())
strict = json.loads((OUT / "strict_split.json").read_text()) if (OUT / "strict_split.json").exists() else None
R1, P1 = rd(OLD_OUT / "rollout_metrics.csv"), rd(OLD_OUT / "planning_episodes.csv")
TK1, TP1 = rd(OLD_OUT / "topk_rollout_metrics.csv"), rd(OLD_OUT / "topk_planning.csv")
HV1 = rd(OLD_OUT / "human_vs_planner.csv")
if LP is not None:
    P = pd.concat([P, LP], ignore_index=True)
splits_present = [s for s, _ in SPLITS if (R.split == s).any()]
notes = []
if "interp_strict" not in splits_present:
    notes.append("The strict split has not finished yet; its rows are missing.")


def pred_rows(split, model, subset, step, what="top1", space=None):
    """Per-seed values for a model on held-out starts."""
    if model == "LeWM":
        if L is None:
            return []
        d = L[(L.split == split) & (L.model == "LeWM") & (L.starts == "test") & (L.subset == subset) & (L.step == step)]
        return d.groupby("seed")[what].mean().tolist()
    space = space or ("cls" if model == "CLS WM" else "patch")
    d = R[(R.split == split) & (R.model == model) & (R.starts == "test") & (R.subset == subset) & (R.step == step) & (R.space == space)]
    return d.groupby("seed")[what].mean().tolist()


# ================================================================ table 1: prediction
v1t = R1[(R1.split == "test")] if R1 is not None else None


def v1_top1(model, step):
    if v1t is None:
        return "–"
    space = "cls" if model == "CLS WM" else "patch"
    d = v1t[(v1t.model == model) & (v1t.space == space) & (v1t.step == step)]
    return pct(d.top1.iloc[0]) if len(d) else "–"


lines = ["| model | v1 (0.5 m grid) | " + " | ".join(f"v2 {lab}" for s, lab in SPLITS if s in splits_present) + " |",
         "|---|---|" + "---|" * len(splits_present)]
for model in ("copy", "nearest nbr", "patch WM", "CLS WM", "LeWM"):
    for step in (1, 5):
        row = f"| {model}, {step} move{'s' if step > 1 else ''} | {v1_top1(model, step) if model != 'LeWM' else '–'} | "
        row += " | ".join(ms(pred_rows(s, model, "all", step)) + "%" if pred_rows(s, model, "all", step) else "–"
                          for s in splits_present) + " |"
        lines.append(row)
pred_all = "\n".join(lines)

lines = ["| model | " + " | ".join(f"{lab}, 1 / 5 moves" for s, lab in SPLITS if s in splits_present) + " |",
         "|---|" + "---|" * len(splits_present)]
for model in ("copy", "nearest nbr", "patch WM", "CLS WM", "LeWM"):
    lines.append(f"| {model} | " + " | ".join(
        (ms(pred_rows(s, model, "moves", 1)) + "% / " + ms(pred_rows(s, model, "moves", 5)) + "%")
        if pred_rows(s, model, "moves", 1) else "–" for s in splits_present) + " |")
pred_moves = "\n".join(lines)

# feature error (patch space) and relative error (LeWM)
lines = ["| model | " + " | ".join(f"{lab}, 1 / 5 moves" for s, lab in SPLITS if s in splits_present) + " |",
         "|---|" + "---|" * len(splits_present)]
for model in ("copy", "nearest nbr", "patch WM"):
    lines.append(f"| {model} (patch MSE) | " + " | ".join(
        ms(pred_rows(s, model, "all", 1, "mse"), 1, "{:.2f}") + " / " + ms(pred_rows(s, model, "all", 5, "mse"), 1, "{:.2f}")
        for s in splits_present) + " |")
for model in ("copy", "nearest nbr", "CLS WM"):
    lines.append(f"| {model} (CLS cosine) | " + " | ".join(
        ms(pred_rows(s, model, "all", 1, "cos", "cls"), 1, "{:.2f}") + " / " + ms(pred_rows(s, model, "all", 5, "cos", "cls"), 1, "{:.2f}")
        for s in splits_present) + " |")
pred_err = "\n".join(lines)

# ================================================================ table 2: planning
def plan_stats(d):
    by = d.groupby("seed").success.mean()
    s = d[d.success]
    return dict(seed=ms(by.values) + "%", ci=ci(d.success), held=pct(d[d.start_heldout].success.mean()) if d.start_heldout.any() else "–",
                n_held=int(d.start_heldout.sum()), steps=f"{s.steps.mean():.1f}", orc=f"{s.oracle.mean():.1f}",
                feat=pct(d.feat_success.mean()), n=len(d))


plan_lines = ["| split | method | success (mean ± sd over seeds) | pooled, 95% CI | from held-out starts | moves when successful | shortest path, same successful episodes | old feature rule | episodes |",
              "|---|---|---|---|---|---|---|---|---|"]
for s, lab in SPLITS:
    for model in ("oracle", "random walk", "CLS WM", "patch WM", "LeWM"):
        d = P[(P.split == s) & (P.model == model)]
        if not len(d):
            continue
        st = plan_stats(d)
        plan_lines.append(f"| {lab} | {model} | {st['seed'] if model not in ('oracle', 'random walk') else pct(d.success.mean())} | {st['ci']} | "
                          f"{st['held']} (n={st['n_held']}) | {st['steps']} | {st['orc']} | {st['feat'] if model != 'oracle' else '–'} | {st['n']} |")
plan_tab = "\n".join(plan_lines)

# same 100-start subset: interp vs strict (fair comparison)
sub_tab = ""
if "interp_strict" in set(P.split):
    keys = set(zip(P[P.split == "interp_strict"].start, P[P.split == "interp_strict"].goal))
    lines = ["| method | interpolation (same 100 starts per seed) | strict interpolation |", "|---|---|---|"]
    for model in ("CLS WM", "patch WM", "LeWM"):
        a = P[(P.split == "interp") & (P.model == model)]
        a = a[[k in keys for k in zip(a.start, a.goal)]]
        b = P[(P.split == "interp_strict") & (P.model == model)]
        if len(a) and len(b):
            lines.append(f"| {model} | {ci(a.success)} | {ci(b.success)} |")
    sub_tab = "\n".join(lines)

# v1 planning
v1_plan = ""
if P1 is not None:
    lines = ["| method | v1 success (feature rule, 1 goal view) | v1 moves when successful |", "|---|---|---|"]
    for model in ("oracle", "random walk", "CLS WM", "patch WM"):
        d = P1[P1.method == model]
        lines.append(f"| {model} | {ci(d.success)} | {d.steps[d.success].mean():.1f} |")
    v1_plan = "\n".join(lines)

# per goal, distance bins, zones (interp)
bins = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 99)]
lines = ["| split | method | SA | SB | SC | " + " | ".join(f"{a}–{b}" if b < 99 else f"{a}+" for a, b in bins) + " |",
         "|---|---|---|---|---|" + "---|" * len(bins)]
for s, lab in SPLITS:
    for model in ("CLS WM", "patch WM", "LeWM", "random walk"):
        d = P[(P.split == s) & (P.model == model)]
        if not len(d):
            continue
        g = [pct(d[d.goal == x].success.mean()) for x in ("SA", "SB", "SC")]
        bn = [pct(d[(d.oracle >= a) & (d.oracle <= b)].success.mean()) if ((d.oracle >= a) & (d.oracle <= b)).any() else "–"
              for a, b in bins]
        lines.append(f"| {lab} | {model} | " + " | ".join(g + bn) + " |")
bin_counts = P[(P.split == "interp") & (P.model == "oracle")]
lines.append("| interpolation | episodes per bin | | | | " + " | ".join(
    str(int(((bin_counts.oracle >= a) & (bin_counts.oracle <= b)).sum())) for a, b in bins) + " |")
goal_tab = "\n".join(lines)

def matched(d):
    """Same-zone success after reweighting its distance bins to the cross-zone episodes' distance mix."""
    acc, wsum = 0.0, 0.0
    for a, b in bins:
        cz = d[d.cross_zone & (d.oracle >= a) & (d.oracle <= b)]
        sz = d[~d.cross_zone & (d.oracle >= a) & (d.oracle <= b)]
        if len(cz) and len(sz):
            acc += len(cz) * sz.success.mean()
            wsum += len(cz)
    return acc / wsum if wsum else np.nan


lines = ["| split | method | start in zone 1 | zone 2 | zone 3 | start zone ≠ goal-view zone | same zone | same zone, reweighted to the cross-zone distance mix |", "|---|---|---|---|---|---|---|---|"]
for s, lab in SPLITS:
    for model in ("CLS WM", "patch WM", "LeWM", "random walk"):
        d = P[(P.split == s) & (P.model == model)]
        if not len(d):
            continue
        z = [pct(d[d.start_zone == f"zone{k}"].success.mean()) for k in (1, 2, 3)]
        lines.append(f"| {lab} | {model} | " + " | ".join(z) + f" | {pct(d[d.cross_zone].success.mean())} (n={int(d.cross_zone.sum())}) | "
                     f"{pct(d[~d.cross_zone].success.mean())} (n={int((~d.cross_zone).sum())}) | {pct(matched(d))} |")
zone_tab = "\n".join(lines)

# ================================================================ table 3: top-k
topk_tab, topk_fig_ok = "", TK is not None and TP is not None
if topk_fig_ok:
    TP["rank_g"] = TP["rank"].where(~TP["rank"].str.startswith("lerf"), "lerf")
    keys = set(zip(TP.start, TP.goal))
    full = P[(P.split == "interp") & (P.model == "patch WM")]
    full = full[[k in keys for k in zip(full.start, full.goal)]]
    lines = ["| ranking | k | next-view accuracy, 1 move (moves only) | patch MSE 1 / 5 moves | planning success, 300 episodes, 95% CI | v1 planning (45 episodes) |",
             "|---|---|---|---|---|---|"]
    fa = [pred_rows("interp", "patch WM", "moves", 1)]
    lines.append(f"| all tokens | 256 | {ms(fa[0])}% | {ms(pred_rows('interp', 'patch WM', 'all', 1, 'mse'), 1, '{:.2f}')} / "
                 f"{ms(pred_rows('interp', 'patch WM', 'all', 5, 'mse'), 1, '{:.2f}')} | {ci(full.success)} | 64% |")
    v1map = {}
    if TP1 is not None:
        TP1["rank_g"] = TP1["rank"].where(~TP1["rank"].str.startswith("lerf"), "lerf")
        v1map = TP1.groupby(["rank_g", "k"]).success.mean().to_dict()
    for rank in ("deepgaze", "lerf_query_a", "lerf_query_b", "random"):
        for k in (64, 16, 4):
            e = TK[(TK["rank"] == rank) & (TK.k == k) & (TK.subset == "moves") & (TK.step == 1)]
            e2 = TK[(TK["rank"] == rank) & (TK.k == k) & (TK.subset == "all")]
            rg = "lerf" if rank.startswith("lerf") else rank
            p = TP[(TP.rank_g == rg) & (TP.k == k)]
            plan = ci(p.success) if rank != "lerf_query_b" else "(pooled with LERF query A: goal category)"
            v1 = pct(v1map.get((rg, k))) if rank != "lerf_query_b" else ""
            lines.append(f"| {rank} | {k} | {ms(e.groupby('seed').top1.mean())}% | "
                         f"{ms(e2[e2.step == 1].groupby('seed').mse.mean(), 1, '{:.2f}')} / {ms(e2[e2.step == 5].groupby('seed').mse.mean(), 1, '{:.2f}')} | "
                         f"{plan} | {v1} |")
    topk_tab = "\n".join(lines)

# ================================================================ table 4: humans
fm = H["first_move_agreement"]
LABEL = {"cls WM": "CLS WM", "cls WM cost": "CLS WM predicted cost", "patch WM cost": "patch WM predicted cost",
         "cls WM predicted steps": "CLS WM predicted moves", "patch WM predicted steps": "patch WM predicted moves"}
cs = H["costtogo_spearman"]
hum_tab = "\n".join([
    "| metric | v1 | v2 |", "|---|---|---|",
    f"| visits | {len(HV1) if HV1 is not None else '–'} | {H['n_visits']} ({H['n_first_move']} with a first move, not already at the shelf) |",
    f"| shopper approach, median / mean | 7 s / 12.9 s | {H['approach_seconds_median']:.0f} s / {H['approach_seconds_mean']:.1f} s |",
    f"| planner success from shopper starts | {pct(HV1.planner_success.mean()) if HV1 is not None else '–'} | {pct(H['planner_success_from_shopper_starts'])} |",
    f"| path overlap (cell Jaccard), median | {HV1.cell_jaccard.median():.2f} | {H['overlap_jaccard_median']:.2f} |",
] + [f"| first-move agreement: {LABEL.get(k, k)} | – | {100 * v['mean']:.0f}% [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}] |" for k, v in fm.items()]
  + [f"| Spearman ρ with approach seconds: {LABEL.get(k, k)} | – | {v['rho']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}] (n={v['n']}) |" for k, v in cs.items()])

# ================================================================ figures
# F1: next-view accuracy (real moves only) vs step, per split
fig, axs = plt.subplots(1, len(splits_present), figsize=(4.6 * len(splits_present), 3.8), sharey=True)
axs = np.atleast_1d(axs)
for ax, s in zip(axs, splits_present):
    for model in ("copy", "nearest nbr", "CLS WM", "patch WM", "LeWM"):
        ys = [np.mean(pred_rows(s, model, "moves", h)) if pred_rows(s, model, "moves", h) else np.nan for h in range(1, 6)]
        sd = [np.std(pred_rows(s, model, "moves", h), ddof=1) if len(pred_rows(s, model, "moves", h)) > 1 else 0 for h in range(1, 6)]
        if np.all(np.isnan(ys)):
            continue
        ax.errorbar(range(1, 6), 100 * np.array(ys), yerr=100 * np.array(sd), fmt="-o", color=COL[model], lw=2, ms=5,
                    capsize=2, label=model)
    ax.set_title(dict(SPLITS)[s], fontsize=10)
    ax.set_xlabel("moves ahead (own predictions fed back)")
    ax.set_xticks(range(1, 6))
    C.style(ax)
axs[0].set_ylabel("next-view accuracy, real moves only (%)")
axs[0].legend(frameon=False, fontsize=8)
fig.suptitle("v2 prediction on held-out points: is the predicted view the true next view? (mean ± sd over 3 seeds)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "comp765v2_prediction.png", dpi=130)

# F2: planning success by split and by distance
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
models = ["oracle", "random walk", "CLS WM", "patch WM", "LeWM"]
w = 0.16
for j, model in enumerate(models):
    xs, ys, lo, hi = [], [], [], []
    for i, (s, lab) in enumerate(SPLITS):
        d = P[(P.split == s) & (P.model == model)]
        if not len(d):
            continue
        a, b = wilson(d.success.sum(), len(d))
        xs.append(i + (j - 2) * w)
        ys.append(100 * d.success.mean())
        lo.append(max(0, ys[-1] - 100 * a))
        hi.append(max(0, 100 * b - ys[-1]))
    axs[0].bar(xs, ys, w * 0.9, color=COL[model], label=model, yerr=[lo, hi], error_kw=dict(ecolor=C.INK, lw=1, capsize=2))
axs[0].set_xticks(range(len(SPLITS)))
axs[0].set_xticklabels([lab for _, lab in SPLITS])
axs[0].set_title("planning success, geometric rule (95% CI)", fontsize=10)
axs[0].legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
for model in ("CLS WM", "patch WM", "LeWM", "random walk"):
    d = P[(P.split == "interp") & (P.model == model)]
    if not len(d):
        continue
    ys = [100 * d[(d.oracle >= a) & (d.oracle <= b)].success.mean() for a, b in bins]
    axs[1].plot(range(len(bins)), ys, "-o", color=COL[model], lw=2, ms=6, label=model)
axs[1].set_xticks(range(len(bins)))
axs[1].set_xticklabels([f"{a}–{b}" if b < 99 else f"{a}+" for a, b in bins])
axs[1].axvline(3.5, color=C.MUTED, lw=1, ls="--")
axs[1].text(3.55, 5, "beyond the\n16-move horizon", fontsize=8, color=C.MUTED)
axs[1].set_xlabel("shortest path to the goal (moves)")
axs[1].set_title("interpolation split: success by distance", fontsize=10)
axs[1].legend(frameon=False, fontsize=8)
for ax in axs:
    ax.set_ylim(0, 105)
    C.style(ax)
fig.tight_layout()
fig.savefig(FIG / "comp765v2_planning.png", dpi=130, bbox_inches="tight")

# F3: top-k
if topk_fig_ok:
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    KS = (4, 16, 64, 256)
    for i, (rank, lab) in enumerate((("deepgaze", "DeepGaze"), ("lerf", "LERF (goal category)"), ("random", "random-k (control)"))):
        acc, pl, plo, phi = [], [], [], []
        for k in KS:
            if k == 256:
                acc.append(100 * np.mean(pred_rows("interp", "patch WM", "moves", 1)))
                p = full
            else:
                rr = ["lerf_query_a", "lerf_query_b"] if rank == "lerf" else [rank]
                e = TK[TK["rank"].isin(rr) & (TK.k == k) & (TK.subset == "moves") & (TK.step == 1)]
                acc.append(100 * e.top1.mean())
                p = TP[(TP.rank_g == rank) & (TP.k == k)]
            a, b = wilson(p.success.sum(), len(p))
            pl.append(100 * p.success.mean())
            plo.append(max(0, pl[-1] - 100 * a))
            phi.append(max(0, 100 * b - pl[-1]))
        x = np.array(KS) * (1 + 0.05 * (i - 1))
        axs[0].plot(x, acc, "-o", color=COL[rank], lw=2, ms=6, label=lab)
        axs[1].errorbar(x, pl, yerr=[plo, phi], fmt="-o", color=COL[rank], lw=2, ms=6, capsize=2, label=lab)
    for ax, t in zip(axs, ("next-view accuracy, 1 move, real moves only (%)", "planning success (%), 300 episodes per point, 95% CI")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(KS)
        ax.set_xticklabels([str(k) for k in KS])
        ax.set_xlabel("k = input patch tokens kept (of 256)")
        ax.set_title(t, fontsize=10)
        C.style(ax)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "comp765v2_topk.png", dpi=130)

# F4: humans
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
names = list(fm)
vals = [100 * fm[k]["mean"] for k in names]
err = [[100 * (fm[k]["mean"] - fm[k]["ci"][0]) for k in names], [100 * (fm[k]["ci"][1] - fm[k]["mean"]) for k in names]]
axs[0].barh(range(len(names)), vals, xerr=err, color=["#eb6834", "#2a78d6", "#8a8f98", "#008300", "#e87ba4"][:len(names)],
            error_kw=dict(ecolor=C.INK, lw=1, capsize=2))
axs[0].set_yticks(range(len(names)))
axs[0].set_yticklabels([LABEL.get(k, k) for k in names])
axs[0].invert_yaxis()
axs[0].set_xlabel("agrees with the shopper's first move (%)")
axs[0].set_title(f"first-move agreement, {H['n_first_move']} shoppers (95% CI)", fontsize=10)
cn = list(cs)
axs[1].barh(range(len(cn)), [cs[k]["rho"] for k in cn],
            xerr=[[cs[k]["rho"] - cs[k]["ci"][0] for k in cn], [cs[k]["ci"][1] - cs[k]["rho"] for k in cn]],
            color=["#eb6834", "#2a78d6", "#eb6834", "#2a78d6", "#008300"][:len(cn)], error_kw=dict(ecolor=C.INK, lw=1, capsize=2))
axs[1].set_yticks(range(len(cn)))
axs[1].set_yticklabels([LABEL.get(k, k) for k in cn])
axs[1].invert_yaxis()
axs[1].set_xlabel("Spearman ρ with the shopper's real approach time")
axs[1].set_title("does predicted distance-to-shelf track real time? (95% CI)", fontsize=10)
for ax in axs:
    C.style(ax)
fig.tight_layout()
fig.savefig(FIG / "comp765v2_humans.png", dpi=130)

# ================================================================ markdown
setup = (f"Dense grid: {rend['valid_views']} valid views at {rend['valid_points']} lattice points (0.25 m × 16 yaws) out of "
         f"{rend['candidate_views']} candidates ({rend['fail_support']} failed the training-support check, {rend['fail_clearance']} the "
         f"clearance check). Rendered at 224×224 in {rend['total_render_h']:.1f} h (median {rend['s_per_view_median']:.1f} s per view). "
         f"At the {fchk['n_shared_poses']} poses shared with the v1 grid, new and old DINOv2 CLS agree (median cosine "
         f"{fchk['cls_cos_median']:.3f}) and every pose retrieves its own v1 view ({100 * fchk['shared_pose_retrieval_top1']:.0f}%).\n\n"
         f"Transitions: {env['n_trans']}, of which {100 * env['blocked_frac']:.0f}% are blocked. Interpolation split: "
         f"{env['interp']['test_states']} held-out views at {env['interp']['test_points']} points, each ringed by training points. "
         f"Extrapolation split: the south end of the aisle (y ≤ {env['extrap_y_cut']:.2f} m), {env['extrap']['test_states']} views. ")
if strict:
    setup += (f"Strict interpolation: the interpolation split minus the {strict['dropped_into_heldout']} training transitions that "
              f"land on a held-out view ({strict['strict_train']} remain), so no held-out image is ever seen in training. ")
setup += "Goal sets: " + "; ".join(f"{g} {env[f'goal_{g}']['goal_set']} views ({', '.join(f'{z} {n}' for z, n in env[f'goal_{g}']['goal_zones'].items())})"
                                    for g in ("SA", "SB", "SC")) + "."

tables = f"""### Setup

{setup}

![v2 environment](../../outputs/figures/comp765v2_env.png)

### Prediction: next-view accuracy on held-out points

All actions (mean ± sd over 3 seeds; v1 = single seed, 0.5 m grid):

{pred_all}

Real moves only (blocked actions excluded, so copying the current view cannot score at 1 move):

{pred_moves}

Feature error (patch models, standardised tokens) and CLS cosine:

{pred_err}

![v2 prediction](../../outputs/figures/comp765v2_prediction.png)

### Planning (geometric success)

{plan_tab}

{('Strict vs plain interpolation on the same 100 starts per seed:' + chr(10) + chr(10) + sub_tab) if sub_tab else ''}

v1 for reference (success = reach the single goal view or DINOv2 cosine ≥ 0.9; 300 episodes):

{v1_plan}

Per goal and by shortest-path distance (moves):

{goal_tab}

NeRF fingerprint check: success by the start view's NeRF zone, and when the start is rendered by a different NeRF than every goal-set view:

{zone_tab}

![v2 planning](../../outputs/figures/comp765v2_planning.png)

### Attention-selected tokens

{topk_tab}

![v2 top-k](../../outputs/figures/comp765v2_topk.png)

### Shoppers vs planner

{hum_tab}

![v2 humans](../../outputs/figures/comp765v2_humans.png)
"""
# ---------------------------------------------------------------- fine-tune control (31_finetune_dino.py)
FTR = rd(OUT / "finetune_rollout.csv")
MR = rd(OUT / "master_results.csv")
if FTR is not None and MR is not None:
    MR = MR.set_index("id")
    def mcell(i, k):
        if i not in MR.index or pd.isna(MR.loc[i, k]):
            return "–"
        r = MR.loc[i]
        sd = f" ±{100 * r[k + '_sd']:.1f}" if not pd.isna(r[k + "_sd"]) else ""
        return f"{100 * r[k]:.1f}% [{100 * r[k + '_lo']:.1f}, {100 * r[k + '_hi']:.1f}]{sd}"
    acc_col, plan_col = "acc", "succ"
    rows_ft = [("patch256", "DINOv2 patch (DINO-WM-style head)", "pretrained, frozen", "256 patch tokens, patch MSE"),
               ("jepa", "JEPA (LeWM-style)", "ViT-Tiny, random init, trained", "JEPA head"),
               ("dino_frozen", "DINOv2 frozen + JEPA head", "pretrained, frozen", "JEPA head"),
               ("dino_ft", "DINOv2 fine-tuned + JEPA head", "pretrained, fine-tuned", "JEPA head")]
    ft_tab = ("| model | encoder | world-model head | strict: next view | strict: planning | extrapolation: next view | extrapolation: planning |\n"
              "|---|---|---|---|---|---|---|\n" + "".join(
                  f"| {n} | {e} | {h} | {mcell('interp_strict-' + c, acc_col)} | {mcell('interp_strict-' + c, plan_col)} | "
                  f"{mcell('extrap-' + c, acc_col)} | {mcell('extrap-' + c, plan_col)} |\n" for c, n, e, h in rows_ft))
    def multi(model, split):
        d = FTR[(FTR.model == model) & (FTR.split == split) & (FTR.starts == "test") & (FTR.subset == "moves")]
        return " / ".join(f"{100 * d[d.step == k].top1.mean():.0f}%" for k in sorted(d.step.unique()))
    steps = sorted(FTR.step.unique())
    ft_multi = (f"Next-view accuracy, real moves, by number of moves imagined ahead ({' / '.join(map(str, steps))}):\n\n" +
                "".join(f"- {m}, {lab}: {multi(m, s)}\n" for m in ("DINOv2 fine-tuned", "DINOv2 frozen + JEPA head")
                        for s, lab in (("interp_strict", "strict"), ("extrap", "extrapolation"))))
    tables += f"""
### Was it the frozen encoder? Fine-tuning control

Same JEPA recipe as the LeWM-style model (next-embedding MSE + 0.1·SIGReg, 192-d latent, AdaLN predictor), 3 seeds each, same planner and episodes.
*Frozen*: DINOv2 ViT-S/14 is kept frozen and only the head trains. *Fine-tuned*: DINOv2 is updated too (encoder lr 1e-5, head lr 3e-4).
Values are from the master table (95% CI, ±sd over seeds).

{ft_tab}
{ft_multi}
![fine-tune control](../../outputs/figures/comp765_bar_key.png)
"""
HL = OUT / "humanlike_summary.json"
if HL.exists():
    hl = json.loads(HL.read_text())
    pc = lambda v: f"{100 * v:.0f}%"
    hl_tab = ("| planner | first-move agreement with shoppers [95% CI] | robot success [95% CI] | route overlap (Jaccard) | median states (planner / shopper) |\n|---|---|---|---|---|\n" +
              "".join(f"| {k} | {pc(v['first_move'][0])} [{pc(v['first_move'][1])}–{pc(v['first_move'][2])}] | {pc(v['robot_success'])} "
                      f"[{pc(v['robot_ci'][0])}–{pc(v['robot_ci'][1])}] | {v['overlap_mean']:.2f} | {v['planner_states_median']:.0f} / {v['human_states_median']:.0f} |\n"
                      for k, v in hl["planners"].items()))
    nm = hl["next_move"]
    nm_tab = ("| shopper next-move model | R² vs chance (all moves) | R² (first moves) |\n|---|---|---|\n" +
              "".join(f"| {k} | {v['all_moves']['r2']:.2f} | {v['first_moves']['r2']:.2f} |\n" for k, v in nm.items()))
    tables += f"""
### Making the planner move like a shopper (options 1 and 2)

{hl['n_test_visits']} shopper approaches on held-out test days. Option 1 adds a habit cost (the shopper action-frequency / previous-move prior) to the
CEM cost; option 2 adds the log-probability of a learned shopper policy (conditional logit on the PCA-16 JEPA latent, goal and previous move).
λ = {hl['lam_habit']} and {hl['lam_policy']}, each the largest value on dev days that cost the robot at most 5 points of success.
Always predicting "forward" matches {pc(hl['always_forward'])} of shopper first moves; a uniform random action {pc(hl['random'])}.

{hl_tab}
Predicting the shopper's next move (McFadden R², higher is better; 0 = uniform chance):

{nm_tab}
![planner vs shoppers](../../outputs/figures/comp765_humanlike_tradeoff.png)
"""
for fname, title in (("master_table.md", "### Master results table (one row per configuration, 95% intervals, chance levels)"),
                     ("human_policy.md", "### Learned shopper first-move policy (5-fold CV by day)")):
    if (OUT / fname).exists():
        tables += f"\n{title}\n\n" + (OUT / fname).read_text()
if (OUT / "human_policy.json").exists():
    pg = json.loads((OUT / "human_policy.json").read_text())["paired_gain_nats"]
    tables += "\nHeld-out log-loss saved per shopper (positive = the first model is better), 95% bootstrap CI:\n\n" + "\n".join(
        f"- {k}: {v['gain']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in pg.items()) + "\n"
if notes:
    tables = "> " + " ".join(notes) + "\n\n" + tables
(HERE / "v2_tables.md").write_text(tables)

narr = (HERE / "v2_narrative.md").read_text() if (HERE / "v2_narrative.md").exists() else ""
section = f"<!-- v2 -->\n\n# v2: denser grid, 3 seeds, geometric success\n\n{narr}\n\n{tables}\n<!-- /v2 -->\n"
md = REPORT.read_text()
if "<!-- v2 -->" in md:
    md = md[:md.index("<!-- v2 -->")] + md[md.index("<!-- /v2 -->") + len("<!-- /v2 -->"):].lstrip("\n")
REPORT.write_text(md.rstrip("\n") + "\n\n" + section)
print(f"wrote {REPORT} and {HERE / 'v2_tables.md'}; notes: {notes}")
