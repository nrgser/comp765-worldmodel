"""Bar charts of the main results (strict split and unseen region), one PNG each, 95% intervals on every bar.
  comp765_bar_key.png         JEPA vs DINOv2 patch on never-seen views: prediction vs planning
  comp765_bar_planning.png    planning success, all planners, with the 'knows its position' bound
  comp765_bar_prediction.png  next-view accuracy (real moves) 1 and 5 moves ahead
  comp765_bar_shoppers.png    learned shopper first-move policy: what explains the first move (McFadden R^2)"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dense import FIG, OUT  # noqa: E402
from wm2 import wilson  # noqa: E402

INK, MUTE, GRID = "#121212", "#5b6670", "#e3e7ea"
COL = {"JEPA": "#e3120b", "DINOv2 patch": "#2e6f8e", "DINOv2 CLS": "#8a96a0", "random walk": "#c9d1d6", "copy current view": "#c9d1d6",
       "DINOv2 frozen + JEPA head": "#1baf7a", "DINOv2 fine-tuned": "#6250d6"}
FT = pd.read_csv(OUT / "finetune_rollout.csv") if (OUT / "finetune_rollout.csv").exists() else None
SPLITS = [("interp_strict", "Strict split\n(never-seen views)"), ("extrap", "Unseen region\n(south end of the aisle)")]
M = pd.read_csv(OUT / "master_results.csv").set_index("id")
R = pd.read_csv(OUT / "rollout_metrics.csv")
L = pd.read_csv(OUT / "lewm_rollout.csv")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTE})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


def bars(ax, groups, series, vals, los, his, width=0.18, label_fs=11):
    """vals[g][s] in 0..1; draws grouped bars with CI whiskers and value labels."""
    n = len(series)
    for j, s in enumerate(series):
        xs = np.arange(len(groups)) + (j - (n - 1) / 2) * width
        v = np.array([vals[g][s] for g in range(len(groups))]) * 100
        lo = np.array([los[g][s] for g in range(len(groups))]) * 100
        hi = np.array([his[g][s] for g in range(len(groups))]) * 100
        ax.bar(xs, v, width * 0.9, color=COL[s], label=s, zorder=2)
        ax.errorbar(xs, v, yerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)], fmt="none", ecolor=INK, lw=1.1, capsize=3, zorder=3)
        for x, vv, hh in zip(xs, v, hi):
            ax.text(x, max(hh, vv) + 2, f"{vv:.0f}%", ha="center", va="bottom", fontsize=label_fs, color=INK,
                    fontweight="bold" if s in ("JEPA", "DINOv2 patch") else "normal")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)


def acc_row(split, model, step):
    """Pooled next-view accuracy on real moves with a Wilson interval."""
    if model == "JEPA":
        d = L[(L.split == split) & (L.model == "LeWM") & (L.starts == "test") & (L.subset == "moves") & (L.step == step)]
    elif model in ("DINOv2 frozen + JEPA head", "DINOv2 fine-tuned"):
        d = FT[(FT.split == split) & (FT.model == model) & (FT.starts == "test") & (FT.subset == "moves") & (FT.step == step)]
    else:
        name, space = {"DINOv2 patch": ("patch WM", "patch"), "DINOv2 CLS": ("CLS WM", "cls"), "copy current view": ("copy", "patch")}[model]
        d = R[(R.split == split) & (R.model == name) & (R.space == space) & (R.starts == "test") & (R.subset == "moves") & (R.step == step)]
    k, n = (d.top1 * d.n).sum(), d.n.sum()
    lo, hi = wilson(k, n)
    return k / n, lo, hi


# ---------------------------------------------------------------- 1. key result
KEY = [("DINOv2 patch", "interp_strict-patch256"), ("JEPA", "interp_strict-jepa"),
       ("DINOv2 frozen + JEPA head", "interp_strict-dino_frozen"), ("DINOv2 fine-tuned", "interp_strict-dino_ft")]
fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, (title, kind) in zip(axs, (("Predicting the next view", "acc"), ("Reaching the shelf (planning)", "succ"))):
    v, lo, hi = {}, {}, {}
    for s, mid in KEY:
        r = M.loc[mid]
        v[s], lo[s], hi[s] = r[kind], r[kind + "_lo"], r[kind + "_hi"]
    bars(ax, [""], [s for s, _ in KEY], [v], [lo], [hi], width=0.2, label_fs=13)
    ax.set_xticks([])
    ax.set_title(title, fontsize=13, loc="left", color=INK)
    style(ax)
axs[0].set_ylabel("on views never seen in training")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=4, fontsize=10.5, bbox_to_anchor=(0.5, 0.055))
fig.suptitle("Fine-tuned DINOv2 predicts and plans best on never-seen views", fontsize=14.5, x=0.02, ha="left", fontweight="bold")
fig.text(0.02, 0.01, "Strict split, 3 seeds; prediction = next-view accuracy on real moves (chance 0.06%); planning = 300 episodes; bars: 95% CI.\n"
         "DINOv2 patch uses the DINO-WM-style head; the other three share the LeWM-style JEPA head (192-d latent, SIGReg).",
         fontsize=9.5, color=MUTE)
fig.tight_layout(rect=(0, 0.13, 1, 0.94))
fig.savefig(FIG / "comp765_bar_key.png", dpi=180)

# ---------------------------------------------------------------- 2. planning
fig, ax = plt.subplots(figsize=(12.5, 5.6))
series = ["random walk", "DINOv2 CLS", "DINOv2 patch", "JEPA", "DINOv2 frozen + JEPA head", "DINOv2 fine-tuned"]
ids = {"random walk": "random", "DINOv2 CLS": "cls", "DINOv2 patch": "patch256", "JEPA": "jepa",
       "DINOv2 frozen + JEPA head": "dino_frozen", "DINOv2 fine-tuned": "dino_ft"}
v = [{s: M.loc[f"{sp}-{ids[s]}", "succ"] for s in series} for sp, _ in SPLITS]
lo = [{s: M.loc[f"{sp}-{ids[s]}", "succ_lo"] for s in series} for sp, _ in SPLITS]
hi = [{s: M.loc[f"{sp}-{ids[s]}", "succ_hi"] for s in series} for sp, _ in SPLITS]
bars(ax, [lab for _, lab in SPLITS], series, v, lo, hi, width=0.135, label_fs=9.5)
for g, (sp, _) in enumerate(SPLITS):
    gv = M.loc[f"{sp}-greedy", "succ"] * 100
    ax.plot([g - 0.42, g + 0.42], [gv, gv], color=INK, ls="--", lw=1.4, zorder=4)
    ax.text(g, gv + 1.5, f"knows its position (no vision): {gv:.0f}%", ha="center", va="bottom", fontsize=10, color=INK)
style(ax)
ax.set_ylim(0, 110)
ax.set_ylabel("reached the shelf (%)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=10.5)
ax.set_title("Planning success: every model with the JEPA head beats the DINO-WM-style heads", fontsize=14, loc="left", fontweight="bold")
fig.text(0.01, 0.005, "300 episodes per model (strict) / 900 (unseen region), 3 seeds; 95% bootstrap CI. Dashed line: greedy walker that "
         "knows its exact position (no vision).", fontsize=9, color=MUTE)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "comp765_bar_planning.png", dpi=180)

# ---------------------------------------------------------------- 3. prediction
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
series = ["copy current view", "DINOv2 CLS", "DINOv2 patch", "JEPA", "DINOv2 frozen + JEPA head", "DINOv2 fine-tuned"]
for ax, step in zip(axs, (1, 5)):
    v, lo, hi = [], [], []
    for sp, _ in SPLITS:
        rows = {s: acc_row(sp, s, step) for s in series}
        v.append({s: r[0] for s, r in rows.items()})
        lo.append({s: r[1] for s, r in rows.items()})
        hi.append({s: r[2] for s, r in rows.items()})
    bars(ax, [lab for _, lab in SPLITS], series, v, lo, hi, width=0.135, label_fs=8.5)
    ax.set_title(f"{step} move ahead" if step == 1 else f"{step} moves ahead (own predictions fed back)", fontsize=12.5, loc="left")
    style(ax)
axs[0].set_ylabel("predicted view = true next view (%)")
axs[1].legend(frameon=False, loc="upper right", fontsize=10.5)
fig.suptitle("Next-view prediction on unseen views: fine-tuned DINOv2 is best on never-seen views; all models struggle in the unseen region",
             fontsize=13.5, x=0.01, ha="left", fontweight="bold")
fig.text(0.01, 0.01, "Real moves only (copying the current view scores 0% by construction); chance 0.06% (one of 1,745 views). "
         "3 seeds pooled; 95% Wilson CI.", fontsize=9, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
fig.savefig(FIG / "comp765_bar_prediction.png", dpi=180)

# ---------------------------------------------------------------- 4. shoppers
H = pd.read_csv(OUT / "human_policy.csv").set_index("model")
rows = [("grid distance + turn", "grid + turn", "#5b6670"),
        ("DINOv2 world model + turn", "DINOv2 world model + turn", COL["DINOv2 patch"]),
        ("JEPA world model + turn", "JEPA world model + turn", COL["JEPA"]),
        ("grid + DINOv2 world model", "grid + DINOv2 world model + turn", "#8fb3c6"),
        ("grid + JEPA world model", "grid + JEPA world model + turn", "#f08a84"),
        ("habit (action prior) + grid", "prior + grid + turn", INK)]
fig, ax = plt.subplots(figsize=(10, 4.8))
y = np.arange(len(rows))[::-1]
for yi, (lab, key, c) in zip(y, rows):
    r = H.loc[key]
    ax.barh(yi, r.r2, 0.62, color=c, zorder=2)
    ax.errorbar(r.r2, yi, xerr=[[r.r2 - r.r2_lo], [r.r2_hi - r.r2]], fmt="none", ecolor=INK, capsize=3, lw=1.1, zorder=3)
    ax.text(r.r2_hi + 0.012, yi, f"{r.r2:.2f}", va="center", fontsize=11, color=INK)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=11)
ax.set_xlim(0, 0.75)
ax.grid(axis="x", color=GRID)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("explains shoppers' first move (McFadden R², 0 = chance)")
fig.suptitle("Shoppers: world-model distance adds nothing beyond grid distance; habit explains most", fontsize=13, x=0.01, ha="left", fontweight="bold")
fig.text(0.01, 0.01, "Softmax policy fitted to 995 shoppers' first moves, 5-fold CV by day; 95% bootstrap CI. World-model features from "
         "models trained on the interpolation split.", fontsize=8.8, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
fig.savefig(FIG / "comp765_bar_shoppers.png", dpi=180)
print("wrote 4 figures to", FIG)
