"""v2 step 5: top-k input tokens (DeepGaze, LERF of the goal category, random) at k = 64 / 16 / 4, 3 seeds,
interpolation split. Rollout metrics on held-out starts + 100 planning episodes per seed per point (300 per
point), drawn from the main planning starts so k = 256 is read from 14_plan's results for the same episodes.
Resumable per (rank, k, seed)."""
import importlib
import time

import numpy as np
import pandas as pd
import torch

from wm2 import DenseEnv, Goals, Latents, Planner, eval_rollouts, patch_scores  # noqa: I001
from dense import OUT, SEEDS
import common as V1

T13 = importlib.import_module("13_train")
P14 = importlib.import_module("14_plan")
from dense import FAST  # noqa: E402
KS = (4,) if FAST else (64, 16, 4)
RANKS = ("deepgaze", "lerf_query_a", "lerf_query_b", "random")
GOALS_OF = {"deepgaze": ("SA", "SB", "SC"), "random": ("SA", "SB", "SC"),
            "lerf_query_a": ("SA",), "lerf_query_b": ("SB", "SC")}
PER_SEED = 100


def episode_subset(eps, goals_allowed):
    """First ~PER_SEED/3 starts per goal from the main planning list (100 per goal there)."""
    per = {"SA": 34, "SB": 33, "SC": 33}
    out, cnt = [], {g: 0 for g in per}
    for s, g in eps:
        if cnt[g] < per[g]:
            cnt[g] += 1
            if g in goals_allowed:
                out.append((s, g))
    return out


def main():
    t0 = time.time()
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    tr = np.load(OUT / "trans_interp_train.npy")
    te = np.load(OUT / "trans_interp_test.npy")
    tm = np.load(OUT / "test_mask_interp.npy")
    test_starts = np.unique(te[:, 0])
    eps = P14.episodes_for(env, goals, "interp", P14.N_PER_GOAL)
    err_csv, plan_csv = OUT / "topk_rollout.csv", OUT / "topk_planning.csv"
    E = [pd.read_csv(err_csv)] if err_csv.exists() else []
    Pl = [pd.read_csv(plan_csv)] if plan_csv.exists() else []
    have = set()
    if Pl:
        have = set(zip(Pl[0]["rank"], Pl[0].k, Pl[0].seed))
    for k in KS:
        for rank in RANKS:
            scores = patch_scores(env, rank)
            for seed in (SEEDS[:1] if FAST else SEEDS):
                if (rank, k, seed) in have:
                    continue
                m = T13.load_or_train_patch(lat, tr, "interp", seed, k=k, rank=rank, scores=scores,
                                            log=lambda s: print(f"[{rank} k{k} s{seed}] {s}", flush=True))
                R = eval_rollouts(env, lat, test_starts, tr, mp=m, baselines=False)
                E.append(R.assign(rank=rank, k=k, seed=seed))
                m.half().eval()
                sub = episode_subset(eps, GOALS_OF[rank])
                pl = Planner(lat, "patch", m, H=16, gen=torch.Generator(device=V1.DEV).manual_seed(seed))
                res = pl.run(env, goals, sub, P14.MAX_STEPS)
                Pl.append(pd.DataFrame(P14.annotate(env, goals, lat, res, tm)).assign(rank=rank, k=k, seed=seed))
                pd.concat(E).to_csv(err_csv, index=False)
                pd.concat(Pl).to_csv(plan_csv, index=False)
                print(f"[{rank} k{k} s{seed}] 1-step MSE {R[(R.step == 1) & (R.subset == 'all')].mse.iloc[0]:.3f}  "
                      f"plan {np.mean([r['success'] for r in res]):.2f} (n={len(res)})  {(time.time() - t0) / 60:.1f} min", flush=True)
                del m, pl
                torch.cuda.empty_cache()
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
