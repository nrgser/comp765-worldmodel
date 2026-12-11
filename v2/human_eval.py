"""Shared pieces for the human-like planner experiments (28_habit_planner, 29_shopper_policy).

Shoppers: the 1,299 test-day stopper visits snapped to the dense grid (15_humans), split by DAY into a
tuning half (dev) and a reporting half (test). Models: the strict-split world models (never saw held-out
views), JEPA (3 seeds) and DINOv2 patch. Metrics: first-move agreement with shoppers, route overlap,
success and moves from shopper starts, and success on the 300 strict-split robot episodes."""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import torch

from wm2 import DenseEnv, Goals, Latents, N_A, Planner, first_per_goal  # noqa: I001
from dense import C, OUT, SEEDS
import common as V1

P14 = importlib.import_module("14_plan")
T13 = importlib.import_module("13_train")
LW = importlib.import_module("17_lewm")
H15 = importlib.import_module("15_humans")
SPLIT = "interp_strict"
N_BOOT = 2000


class Ctx:
    def __init__(self):
        self.env = DenseEnv()
        self.lat = Latents(self.env)
        self.goals = Goals(self.env, self.lat)
        self.names = list(self.goals.sets)
        D = pd.read_pickle(OUT / "humans_v2.pkl")["D"]
        days = pd.read_pickle(C.ROWS_PKL)[["visit_id", "date"]].drop_duplicates("visit_id")
        D = D.merge(days, on="visit_id", how="left")
        dates = np.array(sorted(D.date.unique()))
        perm = np.random.default_rng(0).permutation(dates)
        self.dev_days = set(perm[: len(perm) // 2])
        D["part"] = np.where(D.date.isin(self.dev_days), "dev", "test")
        self.D = D
        self.M = D[(D.first_action >= 0) & ~D.start_success].reset_index(drop=True)   # visits with a first move
        self.ims = None
        self.robot_eps = first_per_goal(P14.episodes_for(self.env, self.goals, SPLIT, P14.N_PER_GOAL))

    def images(self):
        if self.ims is None:
            self.ims = LW.load_images(self.env)
        return self.ims


def load_model(ctx, kind, seed):
    """Planner for the strict-split model; also returns the model's distance scale (median latent distance
    from a state to a goal set) so extra costs are in comparable units across models."""
    gen = torch.Generator(device=V1.DEV).manual_seed(seed)
    if kind == "JEPA":
        ck = torch.load(OUT / f"lewm_{SPLIT}_s{seed}.pt")
        enc, pred = LW.Encoder().to(V1.DEV), LW.Predictor().to(V1.DEV)
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        enc.eval()
        pred.eval()
        Z = LW.encode_all(enc, ctx.images())
        del enc
        pl = Planner(LW.LatAdapter(Z), "vec", pred, H=16, ep_batch=64, gen=gen)
        idx = np.random.default_rng(0).choice(ctx.env.n, 600, replace=False)
        with torch.no_grad():
            ds = [((torch.cdist(Z[idx], Z[ctx.goals.sets[g]]) ** 2).min(1).values / Z.shape[1]).cpu().numpy() for g in ctx.names]
        return pl, float(np.median(np.concatenate(ds))), Z
    tr = np.load(OUT / f"trans_{SPLIT}_train.npy")
    m = T13.load_or_train_patch(ctx.lat, tr, SPLIT, seed)
    m.half().eval()
    pl = Planner(ctx.lat, "patch", m, H=16, gen=gen)
    idx = np.random.default_rng(0).choice(ctx.env.n, 300, replace=False)
    ds = []
    with torch.no_grad():
        for g in ctx.names:
            G = ctx.lat.Pflat[ctx.goals.sets[g]]
            z = ctx.lat.Pflat[idx]
            d = ((z ** 2).sum(1, keepdim=True) + (G ** 2).sum(1)[None] - 2 * z @ G.T).min(1).values / z.shape[1]
            ds.append(d.cpu().numpy())
    return pl, float(np.median(np.concatenate(ds))), None


def first_moves(ctx, pl, pairs):
    gt = [pl._goal_tensors(ctx.goals.sets[n]) for n in ctx.names]
    s = np.array([p[0] for p in pairs])
    g = np.array([ctx.names.index(p[1]) for p in pairs])
    out = {}
    for b in range(0, len(pairs), 32):
        a = pl.first_actions(s[b:b + 32], g[b:b + 32], gt)
        out.update({pairs[b + k]: int(a[k]) for k in range(len(a))})
    return out


def boot(x, rng=np.random.default_rng(0)):
    x = np.asarray(x, float)
    v = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def agreement(ctx, preds_by_seed, part):
    """preds_by_seed: list of {(start, shelf): action}; mean agreement over seeds per visit, CI over visits."""
    V = ctx.M[ctx.M.part == part]
    hits = np.mean([[p[(r.start, r.shelf)] == r.first_action for r in V.itertuples()] for p in preds_by_seed], 0)
    lo, hi = boot(hits)
    return float(hits.mean()), lo, hi, len(V)


def shopper_episodes(ctx, pl, part, max_steps=40):
    """Full planner episodes from each unique shopper start of one part; route overlap with every shopper."""
    V = ctx.D[(ctx.D.part == part) & ~ctx.D.start_success]
    keys = sorted(set(zip(V.start, V.shelf)))
    eps = {(r["start"], r["goal"]): r for r in pl.run(ctx.env, ctx.goals, [(int(s), g) for s, g in keys], max_steps)}
    S = ctx.env.S
    rows = []
    for r in V.itertuples():
        e = eps[(r.start, r.shelf)]
        hc = {(S.i[s], S.j[s]) for s in r.path}
        pc = {(S.i[s], S.j[s]) for s in e["path"]}
        rows.append(dict(jaccard=len(hc & pc) / len(hc | pc), success=e["success"], steps=e["steps"],
                         human_states=len(r.path), planner_states=len(e["path"])))
    return pd.DataFrame(rows)


def robot_success(ctx, pl, n=None, max_steps=40):
    eps = ctx.robot_eps if n is None else ctx.robot_eps[:n]
    res = pl.run(ctx.env, ctx.goals, eps, max_steps)
    return float(np.mean([r["success"] for r in res])), [r["success"] for r in res]


def action_cost(logp_table, lam, scale):
    """Extra cost: lam * scale * mean over the plan of -log pi(a), pi a fixed action distribution (6,)."""
    nl = torch.tensor(-logp_table, dtype=torch.float32, device=V1.DEV)

    def f(acts, go, z):
        return lam * scale * nl[acts].mean(1)
    return f
