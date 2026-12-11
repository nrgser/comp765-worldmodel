"""Option 1: a human-habit term in the planner's cost.

cost(plan) = closest approach to the goal in latent space  +  lam * scale * mean over the plan of -log pi_h(a)
pi_h = how often shoppers take each action as their first move (dev days only, add-one smoothing); scale =
the model's median latent distance to a goal set, so lam is unitless. lam is chosen on dev days only: the
largest lam whose robot success (150 strict episodes, seed 7) stays within 5 points of lam = 0; among those,
the one with the best dev first-move agreement. Then test days are reported for lam = 0 and the chosen lam.
Main model: JEPA (strict split, 3 seeds); DINOv2 patch at lam = 0 and the same lam, seed 7.
Writes habit_planner.json / habit_sweep.csv and comp765_habit_tradeoff.png."""
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import human_eval as HE  # noqa: E402
from dense import FIG, OUT, SEEDS, save_json  # noqa: E402

LAMS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 1.0, 2.0)
N_ROBOT_SWEEP = 150


def main():
    t0 = time.time()
    ctx = HE.Ctx()
    dev = ctx.M[ctx.M.part == "dev"]
    counts = np.bincount(dev.first_action.values, minlength=HE.N_A) + 1.0
    pi_h = counts / counts.sum()
    logp = np.log(pi_h)
    print("shopper first-move habit (dev days):", dict(zip(["fwd", "back", "left", "right", "turn+", "turn-"], pi_h.round(3))), flush=True)
    dev_pairs = sorted(set(zip(dev.start, dev.shelf)))
    test = ctx.M[ctx.M.part == "test"]
    test_pairs = sorted(set(zip(test.start, test.shelf)))

    # ---- sweep (JEPA, seed 7): dev agreement and robot success per lam
    pl, scale, _ = HE.load_model(ctx, "JEPA", SEEDS[0])
    rows = []
    for lam in LAMS:
        pl.extra = HE.action_cost(logp, lam, scale) if lam > 0 else None
        pred = HE.first_moves(ctx, pl, dev_pairs)
        ag = HE.agreement(ctx, [pred], "dev")
        rs, _ = HE.robot_success(ctx, pl, N_ROBOT_SWEEP)
        rows.append(dict(lam=lam, dev_agree=ag[0], dev_lo=ag[1], dev_hi=ag[2], robot_success=rs))
        print(f"  lam {lam}: dev agreement {ag[0]:.3f}  robot success {rs:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "habit_sweep.csv", index=False)
    base = S.loc[S.lam == 0, "robot_success"].iloc[0]
    ok = S[S.robot_success >= base - 0.05]
    lam_star = float(ok.sort_values(["dev_agree", "lam"], ascending=[False, True]).lam.iloc[0])
    print(f"chosen lam = {lam_star}", flush=True)

    # ---- report on test days: JEPA 3 seeds, lam 0 vs lam*
    res = {"pi_h": pi_h.tolist(), "lam_star": lam_star, "sweep": rows, "n_test_visits": len(test), "n_dev_visits": len(dev)}
    for lam in (0.0, lam_star):
        preds, robot, eps = [], [], []
        for seed in SEEDS:
            pl, scale, _ = HE.load_model(ctx, "JEPA", seed)
            pl.extra = HE.action_cost(logp, lam, scale) if lam > 0 else None
            preds.append(HE.first_moves(ctx, pl, test_pairs))
            robot.append(HE.robot_success(ctx, pl)[0])
            eps.append(HE.shopper_episodes(ctx, pl, "test"))
        E = pd.concat(eps)
        ag = HE.agreement(ctx, preds, "test")
        res[f"JEPA_lam{lam}"] = dict(first_move=ag[:3], robot_success=float(np.mean(robot)), robot_by_seed=robot,
                                     overlap_median=float(E.jaccard.median()), overlap_mean=float(E.jaccard.mean()),
                                     overlap_ci=HE.boot(E.jaccard), shopper_start_success=float(E.success.mean()),
                                     planner_states_median=float(E.planner_states.median()),
                                     human_states_median=float(E.human_states.median()))
        print(f"JEPA lam {lam}: {json.dumps(res[f'JEPA_lam{lam}'])}  ({time.time() - t0:.0f}s)", flush=True)
    # ---- DINOv2 patch, seed 7, same two lams (same unitless lam)
    for lam in (0.0, lam_star):
        pl, scale, _ = HE.load_model(ctx, "patch", SEEDS[0])
        pl.extra = HE.action_cost(logp, lam, scale) if lam > 0 else None
        pred = HE.first_moves(ctx, pl, test_pairs)
        ag = HE.agreement(ctx, [pred], "test")
        rs, _ = HE.robot_success(ctx, pl)
        E = HE.shopper_episodes(ctx, pl, "test")
        res[f"patch_lam{lam}"] = dict(first_move=ag[:3], robot_success=rs, overlap_median=float(E.jaccard.median()),
                                      overlap_mean=float(E.jaccard.mean()), overlap_ci=HE.boot(E.jaccard),
                                      shopper_start_success=float(E.success.mean()))
        print(f"patch lam {lam}: {json.dumps(res[f'patch_lam{lam}'])}  ({time.time() - t0:.0f}s)", flush=True)
    # reference rules on the same test visits
    V = ctx.M[ctx.M.part == "test"]
    res["always_forward"] = float((V.first_action == 0).mean())
    res["random"] = 1 / HE.N_A
    save_json(res, OUT / "habit_planner.json")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(100 * S.robot_success, 100 * S.dev_agree, "-o", color="#e3120b", lw=2)
    for r in S.itertuples():
        ax.annotate(f"λ={r.lam:g}", (100 * r.robot_success, 100 * r.dev_agree), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.axhline(100 * res["always_forward"], color="#5b6670", ls="--", lw=1)
    ax.text(ax.get_xlim()[0] + 1, 100 * res["always_forward"] + 1, "always walk forward", fontsize=9, color="#5b6670")
    ax.set_xlabel("robot planning success, strict split (%)")
    ax.set_ylabel("matches shoppers' first move (%)")
    ax.set_title("JEPA planner with a shopper-habit cost: human-likeness vs reaching the shelf", fontsize=11, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e3e7ea")
    fig.tight_layout()
    fig.savefig(FIG / "comp765_habit_tradeoff.png", dpi=170)
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
