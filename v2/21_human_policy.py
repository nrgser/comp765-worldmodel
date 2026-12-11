"""v2: learn how shoppers choose their first move, and ask whether the world model's latent distance helps.

Each shopper's first snapped move (995 visits not already at the shelf) is one of 6 actions. A conditional
logit (softmax over actions) scores action a from the shopper's start s with
  * grid:  change in shortest-path moves to the shelf's success set, dist(T[s, a]) - dist(s)
  * wm:    change in world-model latent distance to the nearest goal-set view, d(pred(s, a)) - d(z_s),
           from the frozen DINOv2 patch model or the trained JEPA (3 interpolation-split seeds averaged)
  * turn:  1 for the two turn actions
  * prior: per-action intercepts (5 free), in the variants that include it
Fitted by maximum likelihood (small L2), evaluated with 5-fold cross-validation grouped by day.
Reports held-out log-loss, McFadden R^2 vs chance, accuracy, bootstrap CIs over visits, and paired
bootstrap CIs for 'both' minus 'grid only'. Writes human_policy.csv / .md / .json."""
import importlib
import json

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from wm2 import ACTIONS, DenseEnv, Goals, Latents, N_A  # noqa: I001
from dense import C, OUT, SEEDS, save_json
import common as V1

T13 = importlib.import_module("13_train")
LW = importlib.import_module("17_lewm")
N_BOOT = 2000
FOLDS = 5


@torch.no_grad()
def patch_delta(env, lat, goals, starts, shelves):
    """d(pred(s, a)) - d(z_s) for every start and action, averaged over the 3 interpolation seeds."""
    names = list(goals.sets)
    out = np.zeros((len(starts), N_A))
    tr = np.load(OUT / "trans_interp_train.npy")
    for seed in SEEDS:
        m = T13.load_or_train_patch(lat, tr, "interp", seed)
        m.eval()
        for gi, g in enumerate(names):
            idx = np.where(shelves == g)[0]
            if not len(idx):
                continue
            G = lat.Pflat[goals.sets[g]]
            gsq = (G ** 2).sum(1)

            def d(z):
                z = z.reshape(len(z), -1)
                return (((z ** 2).sum(1, keepdim=True) + gsq[None] - 2 * z @ G.T).min(1).values / z.shape[1])
            s = torch.tensor(starts[idx], device=V1.DEV)
            base = d(lat.Pt[s])
            for a in range(N_A):
                z = V1.rollout_patch(m, lat, s, torch.full((len(s), 1), a, device=V1.DEV))[:, 0]
                out[idx, a] += ((d(z) - base) / len(SEEDS)).cpu().numpy()
        del m
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def jepa_delta(env, goals, starts, shelves):
    ims = LW.load_images(env)
    out = np.zeros((len(starts), N_A))
    for seed in SEEDS:
        ck = torch.load(OUT / f"lewm_interp_s{seed}.pt")
        enc, pred = LW.Encoder().to(V1.DEV), LW.Predictor().to(V1.DEV)
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        enc.eval()
        pred.eval()
        Z = LW.encode_all(enc, ims)
        for g in goals.sets:
            idx = np.where(shelves == g)[0]
            if not len(idx):
                continue
            G = Z[goals.sets[g]]
            s = torch.tensor(starts[idx], device=V1.DEV)
            base = (torch.cdist(Z[s], G) ** 2).min(1).values / Z.shape[1]
            for a in range(N_A):
                z = pred(Z[s], torch.full((len(s),), a, device=V1.DEV))
                out[idx, a] += (((torch.cdist(z, G) ** 2).min(1).values / Z.shape[1] - base) / len(SEEDS)).cpu().numpy()
        del enc, pred
        torch.cuda.empty_cache()
    return out


def nll_fn(w, X, y, l2=1e-3):
    u = X @ w                                       # V x A
    u = u - u.max(1, keepdims=True)
    lp = u - np.log(np.exp(u).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y].mean() + l2 * (w ** 2).sum(), lp


def fit(X, y):
    w0 = np.zeros(X.shape[2])
    res = minimize(lambda w: nll_fn(w, X, y)[0], w0, method="L-BFGS-B")
    return res.x


def main():
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    D = pd.read_pickle(OUT / "humans_v2.pkl")["D"]
    rows = pd.read_pickle(C.ROWS_PKL)[["visit_id", "date"]].drop_duplicates("visit_id")
    D = D.merge(rows, on="visit_id", how="left")
    M = D[(D.first_action >= 0) & ~D.start_success].reset_index(drop=True)
    y = M.first_action.values.astype(int)
    starts, shelves = M.start.values.astype(int), M.shelf.values
    print(f"{len(M)} shoppers, first-move shares: " + ", ".join(f"{ACTIONS[a]} {np.mean(y == a):.2f}" for a in range(N_A)), flush=True)

    grid = np.array([[goals.dist[g][env.T[s, a]] - goals.dist[g][s] for a in range(N_A)] for s, g in zip(starts, shelves)])
    turn = np.tile((np.arange(N_A) >= 4).astype(float), (len(M), 1))
    wm_p = patch_delta(env, lat, goals, starts, shelves)
    wm_j = jepa_delta(env, goals, starts, shelves)
    prior = np.zeros((len(M), N_A, N_A - 1))
    for a in range(1, N_A):
        prior[:, a, a - 1] = 1.0

    def z(F):
        return (F - F.mean()) / (F.std() + 1e-9)
    feats = {"grid": z(grid)[..., None], "turn": turn[..., None], "wm_patch": z(wm_p)[..., None], "wm_jepa": z(wm_j)[..., None], "prior": prior}
    specs = {
        "grid + turn": ["grid", "turn"],
        "DINOv2 world model + turn": ["wm_patch", "turn"],
        "grid + DINOv2 world model + turn": ["grid", "wm_patch", "turn"],
        "JEPA world model + turn": ["wm_jepa", "turn"],
        "grid + JEPA world model + turn": ["grid", "wm_jepa", "turn"],
        "action prior only": ["prior"],
        "prior + grid + turn": ["prior", "grid", "turn"],
        "prior + DINOv2 world model + turn": ["prior", "wm_patch", "turn"],
        "prior + grid + DINOv2 world model + turn": ["prior", "grid", "wm_patch", "turn"],
        "prior + grid + JEPA world model + turn": ["prior", "grid", "wm_jepa", "turn"],
    }
    dates = np.array(sorted(M.date.unique()))
    fold_of_date = {d: i % FOLDS for i, d in enumerate(np.random.default_rng(0).permutation(dates))}
    fold = M.date.map(fold_of_date).values
    held_lp = {}
    for name, fs in specs.items():
        X = np.concatenate([feats[f] for f in fs], 2)
        lp_all = np.zeros((len(M), N_A))
        for k in range(FOLDS):
            tr, te = fold != k, fold == k
            w = fit(X[tr], y[tr])
            lp_all[te] = nll_fn(w, X[te], y[te], 0)[1]
        held_lp[name] = lp_all
    # fixed baselines
    held_lp["chance (uniform)"] = np.full((len(M), N_A), -np.log(N_A))
    fwd = np.full((len(M), N_A), np.log(1e-3 / (N_A - 1)))
    fwd[:, 0] = np.log(1 - 1e-3)
    held_lp["always forward"] = fwd

    rng = np.random.default_rng(0)
    B = rng.integers(0, len(M), (N_BOOT, len(M)))
    out = []
    ll0 = np.log(N_A)
    for name, lp in held_lp.items():
        nll_v = -lp[np.arange(len(M)), y]
        acc_v = (lp.argmax(1) == y).astype(float) if name != "chance (uniform)" else np.full(len(M), 1 / N_A)
        r2_v = 1 - nll_v / ll0
        nb = nll_v[B].mean(1)
        ab = acc_v[B].mean(1)
        if name == "always forward":           # a constant rule: log-loss would only reflect the smoothing constant
            nll_v = np.full(len(M), np.nan)
            nb = np.full(N_BOOT, np.nan)
        out.append(dict(model=name, nll=nll_v.mean(), nll_lo=np.percentile(nb, 2.5), nll_hi=np.percentile(nb, 97.5),
                        r2=r2_v.mean(), r2_lo=1 - np.percentile(nb, 97.5) / ll0, r2_hi=1 - np.percentile(nb, 2.5) / ll0,
                        acc=acc_v.mean(), acc_lo=np.percentile(ab, 2.5), acc_hi=np.percentile(ab, 97.5)))
    T = pd.DataFrame(out)
    T.to_csv(OUT / "human_policy.csv", index=False)

    # paired: does the world model add to grid distance? (positive = 'both' has lower held-out log-loss)
    pairs = {}
    for both, base in (("grid + DINOv2 world model + turn", "grid + turn"), ("grid + JEPA world model + turn", "grid + turn"),
                       ("prior + grid + DINOv2 world model + turn", "prior + grid + turn"),
                       ("prior + grid + JEPA world model + turn", "prior + grid + turn"),
                       ("DINOv2 world model + turn", "grid + turn"), ("JEPA world model + turn", "grid + turn")):
        dv = (-held_lp[base][np.arange(len(M)), y]) - (-held_lp[both][np.arange(len(M)), y])
        db = dv[B].mean(1)
        pairs[f"{both} vs {base}"] = dict(gain=float(dv.mean()), lo=float(np.percentile(db, 2.5)), hi=float(np.percentile(db, 97.5)))
    # coefficients, fitted on all visits
    coefs = {}
    for name in ("grid + DINOv2 world model + turn", "grid + JEPA world model + turn", "prior + grid + DINOv2 world model + turn"):
        fs = specs[name]
        X = np.concatenate([feats[f] for f in fs], 2)
        w = fit(X, y)
        labels = [f"prior:{ACTIONS[a]}" for a in range(1, N_A)] if "prior" in fs else []
        labels = labels + [f for f in fs if f != "prior"] if "prior" in fs else fs
        coefs[name] = dict(zip(labels, np.round(w, 3).tolist()))
    # how the world-model feature relates to grid distance
    corr = {"wm_patch vs grid": float(np.corrcoef(wm_p.ravel(), grid.ravel())[0, 1]),
            "wm_jepa vs grid": float(np.corrcoef(wm_j.ravel(), grid.ravel())[0, 1])}
    save_json(dict(n=len(M), n_days=len(dates), folds=FOLDS, first_move_shares={ACTIONS[a]: float(np.mean(y == a)) for a in range(N_A)},
                   paired_gain_nats=pairs, coefficients=coefs, feature_correlation=corr), OUT / "human_policy.json")
    lines = ["| policy (fitted on shopper first moves, 5-fold CV by day) | held-out log-loss, nats [95% CI] | McFadden R² vs chance | accuracy [95% CI] |",
             "|---|---|---|---|"]
    for _, r in T.sort_values("nll", na_position="last").iterrows():
        lines.append(f"| {r.model} | " + ("–" if pd.isna(r.nll) else f"{r.nll:.3f} [{r.nll_lo:.3f}, {r.nll_hi:.3f}]") + " | "
                     + ("–" if pd.isna(r.nll) else f"{r.r2:.3f} [{r.r2_lo:.3f}, {r.r2_hi:.3f}]") + " | "
                     + f"{100 * r.acc:.1f}% [{100 * r.acc_lo:.1f}, {100 * r.acc_hi:.1f}] |")
    (OUT / "human_policy.md").write_text("\n".join(lines) + "\n")
    print(T.round(3).to_string())
    print(json.dumps(pairs, indent=1))
    print(json.dumps(coefs, indent=1))
    print(corr)


if __name__ == "__main__":
    main()
