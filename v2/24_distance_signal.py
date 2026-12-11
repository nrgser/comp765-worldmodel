"""v2: is the latent space a good 'how far am I from the goal' signal?

For every state and shelf: latent distance to the nearest goal-set view (the quantity the planner minimises)
vs the true number of moves to the success set (BFS on the grid). Spearman rank correlation, per encoder,
on the strict split's held-out views (images never seen in training) and on the unseen region (extrapolation
split's held-out block), each with that split's own models, mean over 3 seeds, bootstrap 95% CI over states.
  DINOv2 patch: mean squared difference of the 256 standardised tokens (frozen encoder: same for all seeds)
  DINOv2 CLS:   1 - cosine of the CLS vectors (frozen)
  JEPA:         squared L2 in the trained encoder's latent (per split and seed)
Writes distance_signal.csv / .json and prints the table."""
import importlib

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from wm2 import DenseEnv, Goals, Latents  # noqa: I001
from dense import OUT, SEEDS, save_json
import common as V1

LW = importlib.import_module("17_lewm")
N_BOOT = 1000


@torch.no_grad()
def lat_dist_patch(lat, gset):
    G = lat.Pflat[gset]
    gsq = (G ** 2).sum(1)
    out = []
    for b in range(0, lat.Pflat.shape[0], 256):
        z = lat.Pflat[b:b + 256]
        d = (z ** 2).sum(1, keepdim=True) + gsq[None] - 2 * z @ G.T
        out.append((d.min(1).values / z.shape[1]).cpu().numpy())
    return np.concatenate(out)


def lat_dist_cls(lat, gset):
    return 1 - lat.cos[:, gset].max(1)


@torch.no_grad()
def lat_dist_vec(Z, gset):
    return ((torch.cdist(Z, Z[gset]) ** 2).min(1).values / Z.shape[1]).cpu().numpy()


def rho_ci(x, y, rng):
    r = spearmanr(x, y).statistic
    b = [spearmanr(x[i], y[i]).statistic for i in (rng.integers(0, len(x), len(x)) for _ in range(N_BOOT))]
    return float(r), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    ims = LW.load_images(env)
    rng = np.random.default_rng(0)
    rows = []
    for split, lab in (("interp_strict", "strict interpolation (never-seen views)"), ("extrap", "unseen region")):
        held = np.load(OUT / f"test_mask_{split}.npy")
        jepa_Z = []
        for seed in SEEDS:
            ck = torch.load(OUT / f"lewm_{split}_s{seed}.pt")
            enc = LW.Encoder().to(V1.DEV)
            enc.load_state_dict(ck["enc"])
            enc.eval()
            jepa_Z.append(LW.encode_all(enc, ims))
            del enc
        for g in goals.sets:
            gset = goals.sets[g]
            true = goals.dist[g]
            m = held & np.isfinite(true) & (true > 0)            # held-out views not already at the goal
            dist = {"DINOv2 patch (frozen)": [lat_dist_patch(lat, gset)], "DINOv2 CLS (frozen)": [lat_dist_cls(lat, gset)],
                    "JEPA (trained)": [lat_dist_vec(Z, gset) for Z in jepa_Z]}
            for enc_name, ds in dist.items():
                # mean of the per-seed rank correlations; CI from the seed-averaged latent distance
                rs = [spearmanr(d[m], true[m]).statistic for d in ds]
                r, lo, hi = rho_ci(np.mean(ds, 0)[m], true[m], rng)
                rows.append(dict(split=lab, goal=g, encoder=enc_name, rho=float(np.mean(rs)), rho_seed_sd=float(np.std(rs)),
                                 rho_avg_latent=r, lo=lo, hi=hi, n=int(m.sum())))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "distance_signal.csv", index=False)
    S = T.groupby(["split", "encoder"]).agg(rho=("rho", "mean"), lo=("lo", "mean"), hi=("hi", "mean"), n=("n", "sum")).reset_index()
    save_json(S.to_dict("records"), OUT / "distance_signal.json")
    print(T.round(3).to_string())
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
