"""Chart + summary for the human-like planner (options 1 and 2), test days only, JEPA strict split, 3 seeds.
Reads shopper_policy.json and the JEPA results of 28_habit_planner (habit_planner.json, or its log while the
DINOv2 comparison is still running). Writes comp765_bar_human_planner.png and humanlike_summary.json."""
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import human_eval as HE  # noqa: E402
from dense import FIG, LOGS, OUT, save_json  # noqa: E402
from wm2 import wilson  # noqa: E402

pol = json.loads((OUT / "shopper_policy.json").read_text())
if (OUT / "habit_planner.json").exists():
    hab = json.loads((OUT / "habit_planner.json").read_text())
    h0, h1 = hab["JEPA_lam0.0"], hab[f"JEPA_lam{hab['lam_star']}"]
    lam_h = hab["lam_star"]
else:                                               # JEPA part already logged; DINOv2 part still running
    txt = (LOGS / "comp765v2_28_habit.log").read_text()
    lam_h = float(re.search(r"chosen lam = ([0-9.]+)", txt).group(1))
    h0 = json.loads(re.search(r"JEPA lam 0\.0: (\{.*\})", txt).group(1))
    h1 = json.loads(re.search(rf"JEPA lam {lam_h}: (\{{.*\}})", txt).group(1))
p0, p1 = pol["JEPA_policy_lam0.0"], pol[f"JEPA_policy_lam{pol['lam_star']}"]
ctx = HE.Ctx()
V = ctx.M[ctx.M.part == "test"]
fwd = float((V.first_action == 0).mean())

rows = [("plain JEPA planner", p0, "#e3120b"), ("+ habit cost (option 1)", h1, "#f08a84"), ("+ learned shopper policy (option 2)", p1, "#8a1538")]
summary = dict(n_test_visits=len(V), always_forward=fwd, random=1 / 6, lam_habit=lam_h, lam_policy=pol["lam_star"],
               next_move=pol["next_move"],
               planners={lab: dict(first_move=r["first_move"], robot_success=r["robot_success"], robot_ci=list(wilson(round(r["robot_success"] * 300), 300)),
                                   overlap_mean=r["overlap_mean"], overlap_ci=r["overlap_ci"], shopper_start_success=r["shopper_start_success"],
                                   planner_states_median=r["planner_states_median"], human_states_median=r["human_states_median"])
                         for lab, r, _ in rows})
save_json(summary, OUT / "humanlike_summary.json")

INK, MUTE, GRID = "#121212", "#5b6670", "#e3e7ea"
fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
panels = (("Matches shoppers' first move", lambda r: (r["first_move"][0], r["first_move"][1], r["first_move"][2]), 100),
          ("Reaches the shelf (robot episodes)", lambda r: (r["robot_success"], *wilson(round(r["robot_success"] * 300), 300)), 100),
          ("Route overlap with shoppers", lambda r: (r["overlap_mean"], r["overlap_ci"][0], r["overlap_ci"][1]), 1))
for ax, (title, get, sc) in zip(axs, panels):
    for k, (lab, r, c) in enumerate(rows):
        v, lo, hi = get(r)
        ax.bar(k, v * sc, 0.7, color=c, zorder=2)
        ax.errorbar(k, v * sc, yerr=[[max(0, (v - lo) * sc)], [max(0, (hi - v) * sc)]], fmt="none", ecolor=INK, capsize=4, lw=1.1, zorder=3)
        ax.text(k, hi * sc + (2 if sc == 100 else 0.012), f"{v * 100:.0f}%" if sc == 100 else f"{v:.2f}", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=INK)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(["plain", "+ habit\ncost", "+ learned\npolicy"], fontsize=11)
    ax.set_title(title, fontsize=12.5, loc="left")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if sc == 100:
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    else:
        ax.set_ylim(0, 0.3)
axs[0].axhline(100 * fwd, color=MUTE, ls="--", lw=1.2)
axs[0].text(2.45, 100 * fwd + 1.5, f"'always walk forward' rule {100 * fwd:.0f}%", ha="right", fontsize=9.5, color=MUTE, bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
axs[0].axhline(100 / 6, color=MUTE, ls=":", lw=1.2)
axs[0].text(2.45, 100 / 6 + 1.5, "random move 17%", ha="right", fontsize=9.5, color=MUTE, bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5), zorder=5)
fig.suptitle("A learned shopper policy makes the planner start like a shopper, at almost no cost in reaching the shelf; whole routes still differ",
             fontsize=13, x=0.01, ha="left", fontweight="bold")
fig.text(0.01, 0.01, f"JEPA planner (strict split, 3 seeds), {len(V)} shoppers on held-out days; strengths chosen on other days "
         f"(habit λ={lam_h:g}, policy λ={pol['lam_star']:g}). 95% CI.", fontsize=9.5, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
fig.savefig(FIG / "comp765_bar_human_planner.png", dpi=170)
print("wrote", FIG / "comp765_bar_human_planner.png")
print(json.dumps({k: (v["first_move"][0], v["robot_success"], v["overlap_mean"]) for k, v in summary["planners"].items()}, indent=1))

# ---- both trade-off curves on one plot (dev days, JEPA seed 7)
import pandas as pd  # noqa: E402
fig, ax = plt.subplots(figsize=(8, 5))
for f, lab, c in (("habit_sweep.csv", "+ habit cost (option 1)", "#f08a84"), ("shopper_policy_sweep.csv", "+ learned shopper policy (option 2)", "#8a1538")):
    S = pd.read_csv(OUT / f).sort_values("lam")
    ax.plot(100 * S.robot_success, 100 * S.dev_agree, "-o", color=c, lw=2, label=lab)
    for r in S.itertuples():
        if r.lam in (0.05, 0.25, 0.5, 2.0):
            ax.annotate(f"λ={r.lam:g}", (100 * r.robot_success, 100 * r.dev_agree), textcoords="offset points", xytext=(6, -12 if "habit" in lab else 6),
                        fontsize=8.5, color=c)
ax.axhline(100 * fwd, color=MUTE, ls="--", lw=1)
ax.set_ylim(25, 90)
ax.text(21, 100 * fwd + 1.2, "'always walk forward' rule", fontsize=9, color=MUTE)
ax.set_xlabel("reaches the shelf, robot episodes (%)")
ax.set_ylabel("matches shoppers' first move, tuning days (%)")
ax.set_title("More human-like costs success; the learned policy gives the better trade", fontsize=12, loc="left", fontweight="bold")
ax.legend(frameon=False, loc="lower left", fontsize=10)
ax.grid(color=GRID)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "comp765_humanlike_tradeoff.png", dpi=170)
print("wrote", FIG / "comp765_humanlike_tradeoff.png")
