"""Step 4: attention-selected input tokens. Retrain the patch predictor on only the top-k patches of the
current view, ranked by DeepGaze, by LERF relevancy of the goal category, or at random (control).
Output is always the full 256-token next view, so the error and the planning cost stay comparable."""
import argparse
import importlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import (C, DEV, FIG, N_A, OUT, SEED, Env, Latents, Predictor, cem_plan, load_env_meta,  # noqa: E402
                    patch_cost, patch_scores, run_episode, topk_idx, train_patch)

T2 = importlib.import_module("02_train")
P3 = importlib.import_module("03_plan")
KS = (256, 64, 16, 4)
RANKS = ("deepgaze", "lerf_query_a", "lerf_query_b", "random")
COL = {"deepgaze": "#2a78d6", "lerf": "#eb6834", "lerf_query_a": "#eb6834", "lerf_query_b": "#e87ba4",
       "random": "#1baf7a"}
LAB = {"deepgaze": "DeepGaze", "lerf": "LERF (goal category)", "lerf_query_a": "LERF query A",
       "lerf_query_b": "LERF query B", "random": "random-k (control)"}


def get_model(lat, tr, rank, k, scores):
    path = OUT / ("patch_wm_k256.pt" if k == 256 else f"patch_wm_{rank}_k{k}.pt")
    m = Predictor().to(DEV)
    if path.exists():
        m.load_state_dict(torch.load(path))
        m.eval()
    else:
        m = train_patch(lat, tr, k=k, scores=scores, log=print)
        torch.save(m.state_dict(), path)
    m.top = topk_idx(scores, k) if k < 256 else None
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-starts", type=int, default=15, help="planning starts per goal (first n of 03_plan's starts)")
    ap.add_argument("--max-steps", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    env = Env()
    lat = Latents(env)
    meta = load_env_meta()
    tr = np.load(OUT / "trans_train.npy")
    te = np.load(OUT / "trans_test.npy")
    test_starts = np.unique(te[:, 0])
    scores = {r: patch_scores(env, r) for r in RANKS}
    goal_rank = {"SA": "lerf_query_a", "SB": "lerf_query_b", "SC": "lerf_query_b"}

    err_rows, plan_rows = [], []
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    for k in KS:
        for rank in (RANKS if k < 256 else ("all",)):
            m = get_model(lat, tr, rank, k, scores.get(rank, scores["random"]))
            R = T2.eval_rollouts(env, lat, test_starts, mp=m)
            R = R[R.model == "patch WM"].assign(rank=rank, k=k)
            err_rows.append(R)
            print(f"k={k:3d} {rank:16s} test MSE 1-step {R.mse.iloc[0]:.3f} 5-step {R.mse.iloc[-1]:.3f}  "
                  f"top1 1-step {R.top1.iloc[0]:.2f}  ({time.time() - t0:.0f}s)", flush=True)
            m.half().eval()
            for shelf, g in meta["goals"].items():
                if rank.startswith("lerf") and rank != goal_rank[shelf]:
                    continue                       # LERF ranking = relevancy of the goal's own category
                goal = g["state"]
                starts = P3.sample_starts(env, lat, goal, 100, SEED + goal)[:args.n_starts]
                cost = patch_cost(m, lat, goal)
                for s in starts:
                    ok, steps, path = run_episode(env, lat, int(s), goal,
                                                  lambda x: cem_plan(cost, x, rng=gen), args.max_steps)
                    plan_rows.append(dict(k=k, rank=rank, goal=shelf, start=int(s), success=ok, steps=steps,
                                          oracle_steps=int(env.D[s, goal])))
            pd.DataFrame(plan_rows).to_csv(OUT / "topk_planning.csv", index=False)
            pd.concat(err_rows).to_csv(OUT / "topk_rollout_metrics.csv", index=False)

    E = pd.concat(err_rows)
    Pl = pd.DataFrame(plan_rows)
    Pl["rank_g"] = Pl["rank"].where(~Pl["rank"].str.startswith("lerf"), "lerf")
    # k=256 uses every patch: the ranking is irrelevant, so it is the shared right-hand end of every curve
    full_e = E[E["rank"] == "all"]
    full_p = Pl[Pl["rank"] == "all"]

    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    for rank in RANKS:
        d = pd.concat([E[E["rank"] == rank], full_e.assign(rank=rank)])
        for ax, step, met in ((axs[0], 1, "mse"), (axs[1], 5, "mse")):
            q = d[d.step == step].sort_values("k")
            ax.plot(q.k, q[met], "-o", color=COL[rank], lw=2, ms=6, label=LAB[rank])
    for rank in ("deepgaze", "lerf", "random"):
        d = pd.concat([Pl[Pl.rank_g == rank], full_p.assign(rank_g=rank)])
        q = d.groupby("k").success.mean().sort_index() * 100
        axs[2].plot(q.index, q.values, "-o", color=COL[rank], lw=2, ms=6, label=LAB[rank])
    titles = ("test patch MSE, 1-step", "test patch MSE, 5-step rollout",
              f"planning success (%), {args.n_starts} starts x 3 goals")
    for ax, t in zip(axs, titles):
        ax.set_xscale("log", base=2)
        ax.set_xticks(KS)
        ax.set_xticklabels([str(k) for k in KS])
        ax.set_xlabel("k = input patch tokens kept (of 256)")
        ax.set_title(t, fontsize=10)
        C.style(ax)
    axs[0].legend(frameon=False, fontsize=8)
    axs[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "comp765_tokens_vs_k.png", dpi=130)

    tab = (E[E.step.isin([1, 5])].pivot_table(index=["rank", "k"], columns="step", values=["mse", "top1"]).round(3))
    tab.to_csv(OUT / "topk_error_table.csv")
    ptab = Pl.groupby(["rank_g", "k"]).agg(success=("success", "mean"), steps=("steps", "mean"), n=("success", "size"))
    ptab.to_csv(OUT / "topk_planning_table.csv")
    print(tab.to_string())
    print(ptab.round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
