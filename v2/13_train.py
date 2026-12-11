"""v2 step 2b: train the patch and CLS world models (v1 architectures) for 3 seeds x 2 splits, and
evaluate 1-5 step rollouts on held-out starts vs copy and nearest neighbour.
Metrics on all actions and on real moves only (copy cannot score there). Resumable."""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from wm2 import DenseEnv, Latents, eval_rollouts  # noqa: I001  (imports dense, which sets sys.path)
from dense import OUT, SEEDS
import common as V1

from dense import FAST  # noqa: E402
PATCH_STEPS, CLS_STEPS = (200, 200) if FAST else (12000, 8000)


def model_path(kind, split, seed, rank="all", k=256):
    return OUT / (f"{kind}_{split}_s{seed}.pt" if kind == "cls" or k == 256 else f"patch_{split}_{rank}_k{k}_s{seed}.pt")


def load_or_train_patch(lat, tr, split, seed, k=256, rank="all", scores=None, log=print):
    p = model_path("patch", split, seed, rank, k)
    m = V1.Predictor().to(V1.DEV)
    if p.exists():
        m.load_state_dict(torch.load(p))
        m.eval()
    else:
        t0 = time.time()
        m = V1.train_patch(lat, tr, k=k, scores=scores, steps=PATCH_STEPS, seed=seed, log=log)
        torch.save(m.state_dict(), p)
        log(f"  trained {p.name} in {time.time() - t0:.0f}s")
    m.top = V1.topk_idx(scores, k) if k < 256 else None
    return m


def load_or_train_cls(lat, tr, split, seed):
    p = model_path("cls", split, seed)
    m = V1.ClsMLP().to(V1.DEV)
    if p.exists():
        m.load_state_dict(torch.load(p))
        m.eval()
    else:
        m = V1.train_cls(lat, tr, steps=CLS_STEPS, seed=seed)
        torch.save(m.state_dict(), p)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="interp,extrap")
    args = ap.parse_args()
    t0 = time.time()
    env = DenseEnv()
    lat = Latents(env)
    out_csv = OUT / "rollout_metrics.csv"
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["split", "seed"])
    rows = [done]
    for split in args.splits.split(","):
        tr = np.load(OUT / f"trans_{split}_train.npy")
        te = np.load(OUT / f"trans_{split}_test.npy")
        test_starts = np.unique(te[:, 0])
        train_starts = np.random.default_rng(0).choice(np.unique(tr[:, 0]), min(400, len(np.unique(tr[:, 0]))), replace=False)
        base_done = ((done.split == split) & (done.seed == -1)).any()
        if not base_done:                       # baselines do not depend on the seed
            for which, st in (("test", test_starts), ("train", train_starts)):
                B = eval_rollouts(env, lat, st, tr, baselines=True)
                rows.append(B.assign(split=split, seed=-1, starts=which))
            print(f"[{split}] baselines done {time.time() - t0:.0f}s", flush=True)
        for seed in (SEEDS[:1] if FAST else SEEDS):
            if ((done.split == split) & (done.seed == seed)).any():
                continue
            mp = load_or_train_patch(lat, tr, split, seed, log=lambda s: print(f"[{split} s{seed}] {s}", flush=True))
            mc = load_or_train_cls(lat, tr, split, seed)
            for which, st in (("test", test_starts), ("train", train_starts)):
                R = eval_rollouts(env, lat, st, tr, mp=mp, mc=mc, baselines=False)
                rows.append(R.assign(split=split, seed=seed, starts=which))
            pd.concat(rows).to_csv(out_csv, index=False)
            print(f"[{split} s{seed}] done {time.time() - t0:.0f}s", flush=True)
            del mp, mc
            torch.cuda.empty_cache()
    R = pd.concat(rows)
    R.to_csv(out_csv, index=False)
    T = R[(R.starts == "test") & R.step.isin([1, 5])]
    print(T.groupby(["split", "subset", "space", "model", "step"])[["mse", "top1", "top5", "cos"]].agg(["mean", "std"]).round(3).to_string())
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
