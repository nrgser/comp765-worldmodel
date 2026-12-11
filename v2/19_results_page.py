"""Build the complete COMP 765 results page (v1 + v2) from the result files.

Writes worldmodel/comp765_wm/v2/page/index.html and copies the figures to page/fig/. Every number on
the page is computed here from the CSV / JSON outputs; results that have not finished show as pending."""
import html
import json
import shutil

import numpy as np
import pandas as pd

from dense import FIG, HERE, OLD_OUT, OUT
from wm2 import wilson

PAGE = HERE / "page"
(PAGE / "fig").mkdir(parents=True, exist_ok=True)
SPL = [("interp", "Interpolation"), ("interp_strict", "Strict interpolation"), ("extrap", "Extrapolation")]
BINS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 99)]


def rd(p):
    return pd.read_csv(p) if p.exists() else None


def e(s):
    return html.escape(str(s))


R, L = rd(OUT / "rollout_metrics.csv"), rd(OUT / "lewm_rollout.csv")
FTR, FTP = rd(OUT / "finetune_rollout.csv"), rd(OUT / "finetune_planning.csv")
if FTR is not None:
    L = pd.concat([L, FTR[FTR.model != "copy"]], ignore_index=True)
FT1, FT2 = "DINOv2 frozen + JEPA head", "DINOv2 fine-tuned"
LATENT = ("LeWM", FT1, FT2)
P, LP = rd(OUT / "planning_episodes.csv"), rd(OUT / "lewm_planning.csv")
TK, TP = rd(OUT / "topk_rollout.csv"), rd(OUT / "topk_planning.csv")
P = pd.concat([P, LP], ignore_index=True) if LP is not None else P
GB = rd(OUT / "planning_baselines.csv")
P = pd.concat([P, GB], ignore_index=True) if GB is not None else P
P = pd.concat([P, FTP], ignore_index=True) if FTP is not None else P
MR = rd(OUT / "master_results.csv")
HP = rd(OUT / "human_policy.csv")
HPJ = json.loads((OUT / "human_policy.json").read_text()) if (OUT / "human_policy.json").exists() else {}
H = json.loads((OUT / "humans_v2.json").read_text())
ENV = json.loads((OUT / "env.json").read_text())
REND = json.loads((OUT / "render_summary.json").read_text())
FCHK = json.loads((OUT / "features_check.json").read_text())
STRICT = json.loads((OUT / "strict_split.json").read_text())
R1, P1, HV1 = rd(OLD_OUT / "rollout_metrics.csv"), rd(OLD_OUT / "planning_episodes.csv"), rd(OLD_OUT / "human_vs_planner.csv")
TP1 = rd(OLD_OUT / "topk_planning.csv")


def acc(split, model, subset="moves", step=1, what="top1", space=None):
    """Per-seed values on held-out starts."""
    if model in LATENT:
        if L is None:
            return []
        d = L[(L.split == split) & (L.model == model) & (L.starts == "test") & (L.subset == subset) & (L.step == step)]
    else:
        sp = space or ("cls" if model == "CLS WM" else "patch")
        d = R[(R.split == split) & (R.model == model) & (R.starts == "test") & (R.subset == subset) & (R.step == step) & (R.space == sp)]
    return d.groupby("seed")[what].mean().tolist()


def fmt(v, pct=True, nd=0):
    if not len(v):
        return '<span class="pend">not run</span>'
    m = np.mean(v) * (100 if pct else 1)
    s = f"{m:.{nd}f}{'%' if pct else ''}"
    if len(v) > 1:
        s += f'<small> ± {np.std(v, ddof=1) * (100 if pct else 1):.{nd if not pct else 0}f}</small>'
    if 1 < len(v) < 3 or (len(v) == 1 and v != [None]):
        pass
    return s


def ci(s):
    s = np.asarray(s, bool)
    if not len(s):
        return '<span class="pend">not run</span>'
    lo, hi = wilson(s.sum(), len(s))
    return f"{100 * s.mean():.0f}%<small> [{100 * lo:.0f}–{100 * hi:.0f}]</small>"


def seeds_note(d):
    n = d.seed[d.seed >= 0].nunique() if len(d) else 0
    return "" if n in (0, 3) else f' <span class="pend">({n} of 3 seeds)</span>'


def plan(split, model):
    return P[(P.split == split) & (P.model == model)]


# ---------------------------------------------------------------- chart data (headline figure)
models_acc = [FT2, FT1, "LeWM", "patch WM", "CLS WM", "copy"]
models_plan = ["greedy (true position)", FT2, FT1, "LeWM", "patch WM", "CLS WM", "random walk"]
chart = {"splits": [lab for _, lab in SPL], "acc": {}, "plan": {}}
for m in models_acc:
    chart["acc"][m] = [round(100 * np.mean(acc(s, m)), 1) if acc(s, m) else None for s, _ in SPL]
for m in models_plan:
    chart["plan"][m] = [round(100 * plan(s, m).success.mean(), 1) if len(plan(s, m)) else None for s, _ in SPL]

# ---------------------------------------------------------------- key numbers
k_patch_strict = acc("interp_strict", "patch WM")
k_lewm_plan = plan("interp", "LeWM").success.mean()
k_lewm_ex = np.mean(acc("extrap", "LeWM")) if acc("extrap", "LeWM") else np.nan
k_patch_ex = np.mean(acc("extrap", "patch WM"))
cs = H["costtogo_spearman"]
fm = H["first_move_agreement"]

# ---------------------------------------------------------------- tables
def row(cells, cls=""):
    return f'<tr{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}>' + "".join(
        f'<td{" class=n" if i else ""}>{c}</td>' for i, c in enumerate(cells)) + "</tr>"


def head(cells):
    return "<thead><tr>" + "".join(f'<th{" class=n" if i else ""}>{e(c)}</th>' for i, c in enumerate(cells)) + "</tr></thead>"


def v1_acc(model, step):
    if R1 is None:
        return "–"
    sp = "cls" if model == "CLS WM" else "patch"
    d = R1[(R1.split == "test") & (R1.model == model) & (R1.space == sp) & (R1.step == step)]
    return f"{100 * d.top1.iloc[0]:.0f}%" if len(d) else "–"


T_pred = head(["Model", "v1, 1 move (all actions)"] + [f"{lab}, 1 move" for _, lab in SPL] + [f"{lab}, 5 moves" for _, lab in SPL])
T_pred += "<tbody>" + "".join(
    row([m, v1_acc(m, 1) if m not in LATENT else "–"] + [fmt(acc(s, m, "moves", 1)) for s, _ in SPL] + [fmt(acc(s, m, "moves", 5)) for s, _ in SPL],
        "hl" if m in ("patch WM", "LeWM", FT2) else "")
    for m in ("copy", "nearest nbr", "CLS WM", "patch WM", "LeWM", FT1, FT2)) + "</tbody>"

T_pred_all = head(["Model"] + [f"{lab}, 1 / 5 moves" for _, lab in SPL])
T_pred_all += "<tbody>" + "".join(
    row([m] + [f"{fmt(acc(s, m, 'all', 1))} / {fmt(acc(s, m, 'all', 5))}" for s, _ in SPL])
    for m in ("copy", "nearest nbr", "CLS WM", "patch WM", "LeWM", FT1, FT2)) + "</tbody>"

T_err = head(["Measure"] + [f"{lab}, 1 / 5 moves" for _, lab in SPL])
T_err += "<tbody>" + "".join(
    row([lab] + [f"{fmt(acc(s, m, 'all', 1, w, sp), False, 2)} / {fmt(acc(s, m, 'all', 5, w, sp), False, 2)}" for s, _ in SPL])
    for lab, m, w, sp in (("Copy, patch error", "copy", "mse", "patch"), ("Patch model, patch error", "patch WM", "mse", "patch"),
                          ("Copy, CLS cosine", "copy", "cos", "cls"), ("CLS model, CLS cosine", "CLS WM", "cos", "cls"))) + "</tbody>"
rel = [fmt(acc(s, "LeWM", "all", 1, "rel_err"), False, 3) for s, _ in SPL]

T_plan = head(["Split", "Method", "Success, 95% CI", "Mean ± sd over seeds", "From held-out starts", "Moves when successful", "Shortest path (same)", "Old similarity rule"])
rows = []
for s, lab in SPL:
    for m in ("oracle", "random walk", "CLS WM", "patch WM", "LeWM", FT1, FT2):
        d = plan(s, m)
        if not len(d):
            rows.append(row([lab, m, '<span class="pend">not run</span>', "", "", "", "", ""]))
            continue
        by = d.groupby("seed").success.mean().values
        ok = d[d.success]
        rows.append(row([lab, m + seeds_note(d), ci(d.success),
                         fmt(list(by)) if m not in ("oracle", "random walk") else "–",
                         f"{100 * d[d.start_heldout].success.mean():.0f}%<small> n={int(d.start_heldout.sum())}</small>" if d.start_heldout.any() else "–",
                         f"{ok.steps.mean():.1f}", f"{ok.oracle.mean():.1f}",
                         f"{100 * d.feat_success.mean():.0f}%" if m != "oracle" else "–"],
                        "hl" if m == "LeWM" else ""))
T_plan += "<tbody>" + "".join(rows) + "</tbody>"

keys = set(zip(plan("interp_strict", "CLS WM").start, plan("interp_strict", "CLS WM").goal))
T_strict = head(["Method", "Interpolation, same 100 starts", "Strict interpolation"])
T_strict += "<tbody>" + "".join(
    row([m, ci(plan("interp", m)[[k in keys for k in zip(plan("interp", m).start, plan("interp", m).goal)]].success) if len(plan("interp", m)) else "not run",
         ci(plan("interp_strict", m).success) + seeds_note(plan("interp_strict", m))]) for m in ("CLS WM", "patch WM", "LeWM", FT1, FT2)) + "</tbody>"

T_bins = head(["Split", "Method", "SA", "SB", "SC"] + [f"{a}–{b}" if b < 99 else f"{a}+" for a, b in BINS])
rows = []
for s, lab in SPL:
    for m in ("random walk", "CLS WM", "patch WM", "LeWM", FT1, FT2):
        d = plan(s, m)
        if not len(d):
            continue
        rows.append(row([lab, m] + [f"{100 * d[d.goal == g].success.mean():.0f}%" for g in ("SA", "SB", "SC")] +
                        [f"{100 * d[(d.oracle >= a) & (d.oracle <= b)].success.mean():.0f}%" if ((d.oracle >= a) & (d.oracle <= b)).any() else "–"
                         for a, b in BINS]))
oc = plan("interp", "oracle")
rows.append(row(["Interpolation", "episodes per bin", "", "", ""] + [str(int(((oc.oracle >= a) & (oc.oracle <= b)).sum())) for a, b in BINS], "muted"))
T_bins += "<tbody>" + "".join(rows) + "</tbody>"


def matched(d):
    acc_, w = 0.0, 0.0
    for a, b in BINS:
        cz, sz = d[d.cross_zone & (d.oracle >= a) & (d.oracle <= b)], d[~d.cross_zone & (d.oracle >= a) & (d.oracle <= b)]
        if len(cz) and len(sz):
            acc_ += len(cz) * sz.success.mean()
            w += len(cz)
    return acc_ / w if w else np.nan


T_zone = head(["Split", "Method", "Start rendered by another NeRF", "Same NeRF", "Same NeRF, matched distance", "Ratio"])
rows = []
for s, lab in (("interp", "Interpolation"), ("extrap", "Extrapolation")):
    for m in ("random walk", "CLS WM", "patch WM", "LeWM", FT1, FT2):
        d = plan(s, m)
        if not len(d):
            continue
        c, mt = d[d.cross_zone].success.mean(), matched(d)
        rows.append(row([lab, m, f"{100 * c:.0f}%", f"{100 * d[~d.cross_zone].success.mean():.0f}%", f"{100 * mt:.0f}%", f"{c / mt:.2f}"],
                        "hl" if m == "random walk" else ""))
T_zone += "<tbody>" + "".join(rows) + "</tbody>"

v1plan = {m: P1[P1.method == m] for m in ("oracle", "random walk", "CLS WM", "patch WM")}

# top-k
TP["rank_g"] = TP["rank"].where(~TP["rank"].str.startswith("lerf"), "lerf")
tkeys = set(zip(TP.start, TP.goal))
full = plan("interp", "patch WM")
full = full[[k in tkeys for k in zip(full.start, full.goal)]]
v1k = {}
if TP1 is not None:
    TP1["rank_g"] = TP1["rank"].where(~TP1["rank"].str.startswith("lerf"), "lerf")
    v1k = TP1.groupby(["rank_g", "k"]).success.mean().to_dict()
T_topk = head(["Tokens chosen by", "k", "Next-view accuracy (real moves)", "Planning success, 300 episodes", "v1 planning, 45 episodes"])
rows = [row(["All tokens", "256", fmt(acc("interp", "patch WM")), ci(full.success), "64%"], "hl")]
for rank, lab in (("deepgaze", "DeepGaze"), ("lerf", "LERF, goal product"), ("random", "Random (control)")):
    for k in (64, 16, 4):
        rr = ["lerf_query_a", "lerf_query_b"] if rank == "lerf" else [rank]
        a = TK[TK["rank"].isin(rr) & (TK.k == k) & (TK.subset == "moves") & (TK.step == 1)].groupby("seed").top1.mean().tolist()
        p = TP[(TP.rank_g == rank) & (TP.k == k)]
        rows.append(row([lab, str(k), fmt(a), ci(p.success), f"{100 * v1k[(rank, k)]:.0f}%" if (rank, k) in v1k else "–"]))
T_topk += "<tbody>" + "".join(rows) + "</tbody>"

LAB = {"cls WM": "CLS model", "patch WM": "Patch model", "toward shelf": "Step toward the shelf", "shortest path": "Shortest-path move",
       "random (1/6)": "Random move", "cls WM cost": "CLS model, predicted cost", "patch WM cost": "Patch model, predicted cost",
       "cls WM predicted steps": "CLS model, predicted moves", "patch WM predicted steps": "Patch model, predicted moves",
       "oracle grid distance": "Grid distance (reference)"}
T_first = head(["First move chosen by", "Matches the shopper, 95% CI"]) + "<tbody>" + "".join(
    row([LAB.get(k, k), f"{100 * v['mean']:.0f}%<small> [{100 * v['ci'][0]:.0f}–{100 * v['ci'][1]:.0f}]</small>"],
        "hl" if k in ("patch WM", "cls WM") else "") for k, v in sorted(fm.items(), key=lambda kv: -kv[1]["mean"])) + "</tbody>"
T_rho = head(["Predictor of approach time", "Spearman ρ, 95% CI"]) + "<tbody>" + "".join(
    row([LAB.get(k, k), f"{v['rho']:.2f}<small> [{v['ci'][0]:.2f}–{v['ci'][1]:.2f}]</small>"], "hl" if "cost" in k else "")
    for k, v in sorted(cs.items(), key=lambda kv: -kv[1]["rho"])) + "</tbody>"

# v1 vs v2 summary
pat_i, lew_i = plan("interp", "patch WM").success.mean(), plan("interp", "LeWM").success.mean()
T_vs = head(["", "v1 (Dec 3)", "v2"]) + "<tbody>" + "".join(row(r) for r in [
    ["Views in the world", "218 (0.5 m × 8 directions)", f"{REND['valid_views']:,} (0.25 m × 16 directions)"],
    ["Held-out test", "7 cells, images seen as targets", "3 splits incl. strict (no image leaks) and an unseen region"],
    ["Seeds", "1", "3"],
    ["Success rule", "looks like one goal view (DINOv2 cosine ≥ 0.9)", "on the map: in front of the shelf, facing it"],
    ["Patch model, next-view accuracy", "32% (copy 31%)", f"{100 * np.mean(acc('interp', 'patch WM', 'all')):.0f}% (copy {100 * np.mean(acc('interp', 'copy', 'all')):.0f}%); real moves {100 * np.mean(acc('interp', 'patch WM')):.0f}% (copy 0%)"],
    ["Planning, best DINOv2 model", f"CLS {100 * v1plan['CLS WM'].success.mean():.0f}%", f"patch {100 * pat_i:.0f}% (CLS {100 * plan('interp', 'CLS WM').success.mean():.0f}%)"],
    ["Trainable JEPA (LeWM-style)", "–", f"{100 * lew_i:.0f}% planning; next-view {100 * np.mean(acc('interp', 'LeWM')):.0f}% → {100 * k_lewm_ex:.0f}% in a new region"],
    ["Top-k episodes per point", "45", "300 (3 seeds)"],
    ["Shoppers", f"{len(HV1):,} visits, path overlap only", f"{H['n_visits']:,} visits; first move, cost-to-go correlation, overlap"],
    ["Planner success from shopper starts", f"{100 * HV1.planner_success.mean():.0f}%", f"{100 * H['planner_success_from_shopper_starts']:.0f}%"],
]) + "</tbody>"

def mr(cid):
    r = MR[MR.id == cid]
    return r.iloc[0] if len(r) else None


def cell(r, a):
    if r is None or pd.isna(r.get(a)):
        return "–"
    s = f"{100 * r[a]:.0f}%<small> [{100 * r[a + '_lo']:.0f}–{100 * r[a + '_hi']:.0f}]</small>"
    if pd.notna(r.get(a + "_sd")):
        s += f"<small> ±{100 * r[a + '_sd']:.0f}</small>"
    return s


BOUND_ROWS = [("oracle", "Oracle: shortest path on the full map", "upper bound"),
              ("greedy", "Greedy: knows its true position, steps toward the goal, no obstacle map", "location, no vision"),
              ("dino_ft", "DINOv2 fine-tuned + JEPA head", "vision only"), ("dino_frozen", "DINOv2 frozen + JEPA head", "vision only"),
              ("jepa", "JEPA world model (trained encoder)", "vision only"), ("patch256", "DINOv2 patch world model", "vision only"),
              ("cls", "DINOv2 CLS world model", "vision only"), ("random", "Random walk", "lower bound")]
T_bounds = head(["Planner", "What it knows"] + [lab for _, lab in SPL]) + "<tbody>" + "".join(
    row([name, kind] + [cell(mr(f"{s}-{cid}"), "succ") for s, _ in SPL], "hl" if cid in ("greedy",) else "")
    for cid, name, kind in BOUND_ROWS) + "</tbody>"

MCOLS = ["Configuration", "Version", "Encoder", "Input", "Split", "Success rule", "Next-view accuracy, real moves [95% CI] ±sd", "Planning success [95% CI] ±sd", "Episodes (seeds)"]
T_master = head(MCOLS) + "<tbody>" + "".join(
    row([e(r.id), e(r.version), e(r.encoder), e(r["input"]), e(r.split), e(r.success_rule), cell(r, "acc"), cell(r, "succ"),
         "" if pd.isna(r.get("n_ep")) else f"{int(r.n_ep)} ({int(r.n_seeds)})"], "hl" if r.id.endswith(("patch256", "jepa")) else "")
    for _, r in MR.iterrows()) + "</tbody>"

T_policy = ""
if HP is not None:
    T_policy = head(["Shopper first-move policy", "Held-out log-loss [95% CI]", "R² vs chance", "Accuracy [95% CI]"]) + "<tbody>" + "".join(
        row([e(r.model), "–" if pd.isna(r.nll) else f"{r.nll:.3f}<small> [{r.nll_lo:.3f}–{r.nll_hi:.3f}]</small>",
             "–" if pd.isna(r.nll) else f"{r.r2:.2f}", f"{100 * r.acc:.0f}%<small> [{100 * r.acc_lo:.0f}–{100 * r.acc_hi:.0f}]</small>"],
            "hl" if "world model" in r.model and "grid" in r.model else "")
        for _, r in HP.sort_values("nll", na_position="last").iterrows()) + "</tbody>"
pg = HPJ.get("paired_gain_nats", {})
T_gain = head(["Comparison", "Held-out log-loss saved, nats per shopper [95% CI]"]) + "<tbody>" + "".join(
    row([e(k), f"{v['gain']:+.3f}<small> [{v['lo']:+.3f}, {v['hi']:+.3f}]</small>"]) for k, v in pg.items()) + "</tbody>"
gd = mr("interp-greedy")

HL = json.loads((OUT / "humanlike_summary.json").read_text()) if (OUT / "humanlike_summary.json").exists() else None
T_nextmove, T_humanlike = "", ""
if HL:
    T_nextmove = head(["Predicting a shopper's next move (test days)", "All moves: log-loss [95% CI]", "R² vs chance", "First moves: accuracy"]) + "<tbody>" + "".join(
        row([e(k), f"{v['all_moves']['nll']:.3f}<small> [{v['all_moves']['nll_ci'][0]:.3f}–{v['all_moves']['nll_ci'][1]:.3f}]</small>",
             f"{v['all_moves']['r2']:.2f}", f"{100 * v['first_moves']['acc']:.0f}%"], "hl" if "view" in k and "no view" not in k else "")
        for k, v in HL["next_move"].items()) + "</tbody>"
    T_humanlike = head(["JEPA planner (test days)", "Matches shoppers' first move [95% CI]", "Reaches the shelf (robot episodes)",
                        "Route overlap with shoppers", "Success from shoppers' starts", "Route length, planner vs shopper (median states)"]) + "<tbody>" + "".join(
        row([e(k), f"{100 * v['first_move'][0]:.0f}%<small> [{100 * v['first_move'][1]:.0f}–{100 * v['first_move'][2]:.0f}]</small>",
             f"{100 * v['robot_success']:.0f}%<small> [{100 * v['robot_ci'][0]:.0f}–{100 * v['robot_ci'][1]:.0f}]</small>",
             f"{v['overlap_mean']:.2f}<small> [{v['overlap_ci'][0]:.2f}–{v['overlap_ci'][1]:.2f}]</small>",
             f"{100 * v['shopper_start_success']:.0f}%", f"{v['planner_states_median']:.0f} vs {v['human_states_median']:.0f}"],
            "hl" if "policy" in k else "") for k, v in HL["planners"].items()) + "</tbody>"

FT_ROWS = [("patch256", "DINOv2 patch (DINO-WM-style head)", "pretrained, frozen", "256 tokens, patch MSE"),
           ("jepa", "JEPA (LeWM style)", "random init, trained", "JEPA head"),
           ("dino_frozen", "DINOv2 frozen + JEPA head", "pretrained, frozen", "JEPA head"),
           ("dino_ft", "DINOv2 fine-tuned + JEPA head", "pretrained, fine-tuned", "JEPA head")]
T_ft = head(["Model", "Encoder", "World-model head"] + [f"{lab}: {k}" for _, lab in SPL[1:] for k in ("next view", "planning")]) + "<tbody>" + "".join(
    row([name, enc, hd] + [cell(mr(f"{s}-{cid}"), k) for s, _ in SPL[1:] for k in ("acc", "succ")], "hl" if cid == "dino_ft" else "")
    for cid, name, enc, hd in FT_ROWS) + "</tbody>"

for f in ("comp765v2_env.png", "comp765v2_prediction.png", "comp765v2_planning.png", "comp765v2_topk.png", "comp765v2_humans.png",
          "comp765_prediction_examples.png", "comp765v2_paths_on_map.png", "comp765v2_planner_walkthrough_ep2.mp4", "comp765v2_planner_walkthrough_ep2_poster.png", "comp765_bar_human_planner.png", "comp765_humanlike_tradeoff.png", "comp765_bar_key.png"):
    shutil.copy(FIG / f, PAGE / "fig" / f)

pending = [lab for s, lab in SPL if not acc(s, "LeWM")] + (["strict planning"] if seeds_note(plan("interp_strict", "patch WM")) or not len(plan("interp_strict", "LeWM")) else [])
fill = {
    "CHART": json.dumps(chart),
    "PENDING": ("<p class=note>Still running when this page was built: " + e(", ".join(pending)) + ". Cells marked pending fill in on the next update.</p>") if pending else "",
    "VIEWS": f"{REND['valid_views']:,}", "POINTS": str(REND["valid_points"]),
    "K_STRICT": f"{100 * np.mean(k_patch_strict):.0f}%" if k_patch_strict else "pending",
    "K_LEWM_PLAN": f"{100 * k_lewm_plan:.0f}%", "K_LEWM_EX": f"{100 * k_lewm_ex:.0f}%", "K_PATCH_EX": f"{100 * k_patch_ex:.0f}%",
    "K_RHO": f"{cs['patch WM cost']['rho']:.2f}", "K_RHO_GRID": f"{cs['oracle grid distance']['rho']:.2f}",
    "PATCH_I": f"{100 * np.mean(acc('interp', 'patch WM')):.0f}%", "PATCH_PLAN": f"{100 * pat_i:.0f}%",
    "CLS_PLAN": f"{100 * plan('interp', 'CLS WM').success.mean():.0f}%",
    "FM_PATCH": f"{100 * fm['patch WM']['mean']:.0f}%", "FM_CLS": f"{100 * fm['cls WM']['mean']:.0f}%", "FM_SHELF": f"{100 * fm['toward shelf']['mean']:.0f}%",
    "FM_FWD": f"{100 * H['first_action_dist']['forward'] / H['n_first_move']:.0f}%", "NV": f"{H['n_visits']:,}", "NFM": f"{H['n_first_move']:,}",
    "RENDER_H": f"{REND['total_render_h']:.1f}", "S_VIEW": f"{REND['s_per_view_median']:.1f}", "CAND": f"{REND['candidate_views']:,}",
    "FAIL_SUP": f"{REND['fail_support']:,}", "FAIL_CLR": f"{REND['fail_clearance']:,}", "SHARED": str(FCHK["n_shared_poses"]),
    "COS": f"{FCHK['cls_cos_median']:.2f}", "BLOCK": f"{100 * ENV['blocked_frac']:.0f}%", "NTRANS": f"{ENV['n_trans']:,}",
    "I_STATES": str(ENV["interp"]["test_states"]), "I_POINTS": str(ENV["interp"]["test_points"]),
    "X_STATES": str(ENV["extrap"]["test_states"]), "X_CUT": f"{ENV['extrap_y_cut']:.2f}",
    "DROP": f"{STRICT['dropped_into_heldout']:,}", "KEEP": f"{STRICT['strict_train']:,}",
    "G22": str(ENV["goal_S22"]["goal_set"]), "G2": str(ENV["goal_S2"]["goal_set"]), "G3": str(ENV["goal_S3"]["goal_set"]),
    "REL": " / ".join(rel), "APPROACH": f"{H['approach_seconds_median']:.0f}",
    "T_PRED": T_pred, "T_PRED_ALL": T_pred_all, "T_ERR": T_err, "T_PLAN": T_plan, "T_STRICT": T_strict, "T_BINS": T_bins,
    "T_ZONE": T_zone, "T_FT": T_ft,
    "FT_ACC": f"{100 * mr('interp_strict-dino_ft').acc:.0f}%", "FT_PLAN": f"{100 * mr('interp_strict-dino_ft').succ:.0f}%",
    "FR_PLAN": f"{100 * mr('interp_strict-dino_frozen').succ:.0f}%", "JE_PLAN": f"{100 * mr('interp_strict-jepa').succ:.0f}%",
    "PA_PLAN": f"{100 * mr('interp_strict-patch256').succ:.0f}%", "PA_ACC": f"{100 * mr('interp_strict-patch256').acc:.0f}%",
    "JE_ACC": f"{100 * mr('interp_strict-jepa').acc:.0f}%", "T_NEXTMOVE": T_nextmove, "T_HUMANLIKE": T_humanlike,
    "HL_N": str(HL["n_test_visits"]) if HL else "", "T_BOUNDS": T_bounds, "T_MASTER": T_master, "T_POLICY": T_policy, "T_GAIN": T_gain,
    "GREEDY": f"{100 * gd.succ:.0f}%", "CHANCE_ACC": f"{100 / len(pd.read_csv(OUT / 'views.csv')):.2f}%",
    "GAIN_P": f"{pg.get('grid + DINOv2 world model + turn vs grid + turn', {}).get('gain', float('nan')):+.3f}",
    "R2_GRID": f"{HP.set_index('model').loc['grid + turn', 'r2']:.2f}", "R2_PRIOR": f"{HP.set_index('model').loc['prior + grid + turn', 'r2']:.2f}",
    "R2_WM": f"{HP.set_index('model').loc['DINOv2 world model + turn', 'r2']:.2f}", "T_TOPK": T_topk, "T_FIRST": T_first, "T_RHO": T_rho, "T_VS": T_vs,
}
tpl = (HERE / "page_template.html").read_text()
for k, v in fill.items():
    tpl = tpl.replace("{{" + k + "}}", v)
assert "{{" not in tpl, tpl[tpl.index("{{"):tpl.index("{{") + 40]
(PAGE / "index.html").write_text(tpl)
print("wrote", PAGE / "index.html", "pending:", pending)
