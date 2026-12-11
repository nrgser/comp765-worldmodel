"""v2 step 3: CEM-MPC planning to shelf goal SETS with geometric success, 3 seeds x 2 splits x {patch, CLS},
300 episodes each (100 per goal, the same starts for every seed and model within a split), plus random walk
and the BFS oracle. Resumable per (split, seed, model).

  python 14_plan.py --smoke          # 5 episodes per method, interp split, seed 7
  python 14_plan.py                  # full run"""
import argparse
import importlib
import time

import numpy as np
import pandas as pd
import torch

from wm2 import DenseEnv, Goals, Latents, Planner, random_walk  # noqa: I001
from dense import OUT, SEEDS
import common as V1

T13 = importlib.import_module("13_train")
from dense import FAST  # noqa: E402
N_PER_GOAL = 2 if FAST else 100
MAX_STEPS = 12 if FAST else 40


def episodes_for(env, goals, split, n_per_goal, seed=0):
    rng = np.random.default_rng(1000 + {"interp": 0, "extrap": 1}[split.replace("_strict", "")] + seed)  # strict reuses interp starts
    eps = []
    for g in goals.sets:
        ok = np.where(~goals.success[g] & np.isfinite(goals.dist[g]))[0]
        eps += [(int(s), g) for s in rng.choice(ok, n_per_goal, replace=False)]
    return eps


def annotate(env, goals, lat, res, test_mask):
    S = env.S
    rows = []
    for r in res:
        g, s = r["goal"], r["start"]
        gz = set(S.zone[goals.sets[g]])
        rows.append(dict(goal=g, start=s, success=r["success"], steps=r["steps"], final=r["final"],
                         oracle=float(goals.dist[g][s]), start_zone=S.zone[s], cross_zone=S.zone[s] not in gz,
                         start_heldout=bool(test_mask[s]),
                         feat_success=bool(goals.feat_success[g][r["path"]].any()),
                         final_feat_cos=float(lat.cos[r["final"], goals.sets[g]].max())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--splits", default="interp,extrap")
    ap.add_argument("--subset", action="store_true", help="plan only the first 100 starts (34/33/33 per goal)")
    args = ap.parse_args()
    t0 = time.time()
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    out_csv = OUT / ("planning_smoke.csv" if args.smoke else "planning_episodes.csv")
    done = pd.read_csv(out_csv) if out_csv.exists() and not args.smoke else pd.DataFrame(columns=["split", "seed", "model"])
    rows = [done]
    paths = {}
    splits_ = ["interp"] if args.smoke else args.splits.split(",")
    seeds = SEEDS[:1] if args.smoke else SEEDS
    npg = 2 if args.smoke else N_PER_GOAL
    for split in splits_:
        tm = np.load(OUT / f"test_mask_{split}.npy")
        tr = np.load(OUT / f"trans_{split}_train.npy")
        eps = episodes_for(env, goals, split, npg)
        if args.subset:
            from wm2 import first_per_goal
            eps = first_per_goal(eps)
        if not ((done.split == split) & (done.model == "oracle")).any():
            orc = [dict(start=s, goal=g, success=True, steps=int(goals.dist[g][s]), final=s, path=[s]) for s, g in eps]
            rows.append(pd.DataFrame(annotate(env, goals, lat, orc, tm)).assign(split=split, seed=-1, model="oracle"))
            rw = random_walk(env, goals, eps, np.random.default_rng(0), MAX_STEPS)
            rows.append(pd.DataFrame(annotate(env, goals, lat, rw, tm)).assign(split=split, seed=-1, model="random walk"))
        for seed in seeds:
            for kind in ("cls", "patch"):
                name = "CLS WM" if kind == "cls" else "patch WM"
                if ((done.split == split) & (done.seed == seed) & (done.model == name)).any():
                    continue
                if kind == "cls":
                    m = T13.load_or_train_cls(lat, tr, split, seed)
                else:
                    m = T13.load_or_train_patch(lat, tr, split, seed)
                    m.half().eval()
                gen = torch.Generator(device=V1.DEV).manual_seed(seed)
                pl = Planner(lat, kind, m, H=16, ep_batch=16 if kind == "patch" else 64, gen=gen)
                t1 = time.time()
                res = pl.run(env, goals, eps, MAX_STEPS, log=(lambda s: print(f"[{split} s{seed} {name}] {s}", flush=True))
                             if kind == "patch" else None)
                rows.append(pd.DataFrame(annotate(env, goals, lat, res, tm)).assign(split=split, seed=seed, model=name))
                paths[(split, seed, name)] = [r["path"] for r in res]
                R = pd.concat(rows)
                R.to_csv(out_csv, index=False)
                print(f"[{split} s{seed} {name}] success {np.mean([r['success'] for r in res]):.3f} "
                      f"({time.time() - t1:.0f}s; total {(time.time() - t0) / 60:.1f} min)", flush=True)
                del m, pl
                torch.cuda.empty_cache()
    if paths:
        old = pd.read_pickle(OUT / "planning_paths.pkl") if (OUT / "planning_paths.pkl").exists() and not args.smoke else {}
        old.update(paths)
        pd.to_pickle(old, OUT / ("planning_paths_smoke.pkl" if args.smoke else "planning_paths.pkl"))
    R = pd.concat(rows)
    print(R.groupby(["split", "model"]).agg(success=("success", "mean"), feat=("feat_success", "mean"),
                                            steps=("steps", "mean"), n=("success", "size")).round(3).to_string())
    if args.smoke:
        print(R[["split", "model", "goal", "start", "success", "steps", "oracle"]].to_string())
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
