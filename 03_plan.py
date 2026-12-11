"""Step 3: CEM-MPC planning in latent space towards the three goal views, vs random walk and oracle."""
import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import (C, DEV, FIG, MCOL, N_A, OUT, SEED, ClsMLP, Env, Latents, Predictor, cem_plan,  # noqa: E402
                    cls_cost, is_success, load_env_meta, patch_cost, run_episode)


def load_models(lat):
    mp = Predictor().to(DEV)
    mp.load_state_dict(torch.load(OUT / "patch_wm_k256.pt"))
    mp.half().eval()
    mp.top = None
    mc = ClsMLP().to(DEV)
    mc.load_state_dict(torch.load(OUT / "cls_wm.pt"))
    mc.eval()
    return mp, mc


def sample_starts(env, lat, goal, n, seed):
    rng = np.random.default_rng(seed)
    ok = [s for s in range(env.n) if not is_success(env, lat, s, goal)]
    return rng.choice(ok, n, replace=False)


def mpc_policy(cost, H, gen):
    return lambda s: cem_plan(cost, s, H=H, rng=gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-starts", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    env = Env()
    lat = Latents(env)
    meta = load_env_meta()
    is_test = np.array(meta["is_test"])
    mp, mc = load_models(lat)
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    rows, paths = [], {}
    for shelf, g in meta["goals"].items():
        goal = g["state"]
        starts = sample_starts(env, lat, goal, args.n_starts, SEED + goal)
        pols = {"patch WM": mpc_policy(patch_cost(mp, lat, goal), args.horizon, gen),
                "CLS WM": mpc_policy(cls_cost(mc, lat, goal), args.horizon, gen),
                "random walk": lambda s: int(rng.integers(N_A))}
        for i, s in enumerate(starts):
            for name, pol in pols.items():
                ok, steps, path = run_episode(env, lat, int(s), goal, pol, args.max_steps)
                rows.append(dict(goal=shelf, start=int(s), start_test_cell=bool(is_test[s]), method=name,
                                 success=ok, steps=steps, oracle_steps=int(env.D[s, goal]),
                                 final_cos=float(lat.cos[path[-1], goal]), final_dist=int(env.D[path[-1], goal])))
                paths[(shelf, int(s), name)] = path
            rows.append(dict(goal=shelf, start=int(s), start_test_cell=bool(is_test[s]), method="oracle",
                             success=True, steps=int(env.D[s, goal]), oracle_steps=int(env.D[s, goal]),
                             final_cos=1.0, final_dist=0))
            if i % 20 == 0:
                print(f"{shelf} {i}/{len(starts)}  {time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "planning_episodes.csv", index=False)
    pd.to_pickle(paths, OUT / "planning_paths.pkl")

    summ = (R.groupby(["goal", "method"])
            .apply(lambda d: pd.Series(dict(success=d.success.mean(), steps_if_success=d.steps[d.success].mean(),
                                            median_steps=d.steps[d.success].median(),
                                            oracle_steps=d.oracle_steps[d.success].mean(),
                                            final_dist_fail=d.final_dist[~d.success].mean(), n=len(d))))
            .reset_index())
    pooled = (R.groupby("method").apply(lambda d: pd.Series(dict(
        success=d.success.mean(), success_test_cells=d.success[d.start_test_cell].mean(),
        success_train_cells=d.success[~d.start_test_cell].mean(), steps_if_success=d.steps[d.success].mean(),
        oracle_steps=d.oracle_steps[d.success].mean(), n=len(d)))).reset_index())
    summ.to_csv(OUT / "planning_summary.csv", index=False)
    pooled.to_csv(OUT / "planning_pooled.csv", index=False)

    order = ["oracle", "patch WM", "CLS WM", "random walk"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    goals = list(meta["goals"])
    w = 0.2
    for j, m in enumerate(order):
        d = summ.set_index(["goal", "method"])
        sr = [d.loc[(g, m), "success"] * 100 for g in goals]
        st = [d.loc[(g, m), "steps_if_success"] for g in goals]
        xs = np.arange(len(goals)) + (j - 1.5) * w
        axs[0].bar(xs, sr, w * 0.9, color=MCOL[m], label=m)
        axs[1].bar(xs, st, w * 0.9, color=MCOL[m], label=m)
    for ax, t in zip(axs, ("success rate (%)", "steps to goal (successful episodes, mean)")):
        ax.set_xticks(range(len(goals)))
        ax.set_xticklabels([f"goal: facing {g}" for g in goals])
        ax.set_title(t, fontsize=10)
        C.style(ax)
    axs[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f"CEM-MPC in DINOv2 latent space, horizon {args.horizon}, {args.n_starts} random starts per goal, "
                 f"max {args.max_steps} steps", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "comp765_planning_success.png", dpi=130)
    print(summ.round(2).to_string())
    print(pooled.round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
