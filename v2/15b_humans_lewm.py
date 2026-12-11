"""v2 step 4b: the shopper-vs-planner comparison of 15_humans, repeated with the LeWM (JEPA) world model.

Reuses 15_humans' snapped visits (humans_v2.pkl: same 1,299 test-day stopper visits, same starts, same first
moves, same DINO-WM plans) and computes the identical metrics for LeWM, so the numbers sit next to DINO-WM's:
  * first-move agreement with the shopper (planner first action from CEM-MPC, horizon 16), per seed averaged,
    with bootstrap CIs, and the paired difference LeWM - DINO-WM over the same visits
  * Spearman of the planner's predicted cost-to-go / steps at the shopper's start with the real approach seconds
  * full planner episodes (40-step cap, true-state success) from the shoppers' starts: success and the cell
    Jaccard overlap with the shopper's path; seed 7 is like-for-like with 15_humans (patch WM seed 7)
LeWM checkpoints: lewm_interp_s<seed>.pt written by 17_lewm (trained on trans_interp_train, as the DINO-WM
models used here). Uses whichever seeds exist when run. Writes humans_lewm.json / humans_lewm.csv only."""
import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from wm2 import DenseEnv, Goals, Latents, Planner  # noqa: I001
from dense import OUT, SEEDS, save_json
import common as V1

H15 = importlib.import_module("15_humans")
L17 = importlib.import_module("17_lewm")
N_BOOT = 1000


def boot(fn, n, rng):
    vals = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def main():
    t0 = time.time()
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    names = list(goals.sets)
    H = pd.read_pickle(OUT / "humans_v2.pkl")
    D, plan_dino, ep_dino = H["D"], H["plan"], H["episodes"]
    dino_seeds = sorted({s for _, s in plan_dino})
    seeds = [s for s in SEEDS if (OUT / f"lewm_interp_s{s}.pt").exists()]
    print(f"{len(D)} visits from humans_v2.pkl; LeWM seeds available: {seeds}", flush=True)
    keys = sorted(set(zip(D.start, D.shelf)))
    ks = np.array([k[0] for k in keys])
    kg = np.array([names.index(k[1]) for k in keys])
    ims = L17.load_images(env)
    plan, eps = {}, {}
    uk = [(int(s), g) for s, g in keys if not goals.success[g][s]]
    for seed in seeds:
        ck = torch.load(OUT / f"lewm_interp_s{seed}.pt", map_location=V1.DEV)
        enc, pred = L17.Encoder().to(V1.DEV), L17.Predictor().to(V1.DEV)
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        enc.eval()
        pred.eval()
        with torch.no_grad():
            Z = L17.encode_all(enc, ims)
        la = L17.LatAdapter(Z)
        pl = Planner(la, "vec", pred, H=16, ep_batch=64, gen=torch.Generator(device=V1.DEV).manual_seed(seed))
        gt = [pl._goal_tensors(goals.sets[n]) for n in names]
        A, Cst, Tst = [], [], []
        for b in range(0, len(keys), 32):
            a, c, t = pl.first_actions(ks[b:b + 32], kg[b:b + 32], gt, return_cost=True)
            A.append(a)
            Cst.append(c)
            Tst.append(t)
        plan[seed] = dict(zip(keys, zip(np.concatenate(A), np.concatenate(Cst), np.concatenate(Tst))))
        print(f"  first actions for {len(keys)} starts, s{seed}, {time.time() - t0:.0f}s", flush=True)
        pl = Planner(la, "vec", pred, H=16, ep_batch=64, gen=torch.Generator(device=V1.DEV).manual_seed(seed))
        eps[seed] = {(r["start"], r["goal"]): r for r in pl.run(env, goals, uk, 40)}
        print(f"  full episodes from {len(uk)} shopper starts, s{seed}, {time.time() - t0:.0f}s", flush=True)
        del enc, pred, pl, Z
        torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    res = dict(lewm_seeds=seeds, dino_seeds=dino_seeds, n_visits=len(D))
    # ---- first-move agreement (same visit filter as 15_humans)
    M = D[(D.first_action >= 0) & ~D.start_success].reset_index(drop=True)
    res["n_first_move"] = len(M)
    hit = {"LeWM": np.mean([[plan[s][(r.start, r.shelf)][0] == r.first_action for r in M.itertuples()] for s in seeds], 0)}
    for kind in ("cls", "patch"):
        hit[f"{kind} WM"] = np.mean([[plan_dino[(kind, s)][(r.start, r.shelf)][0] == r.first_action for r in M.itertuples()]
                                     for s in dino_seeds], 0)
    hit["toward shelf"] = np.array([H15.toward_shelf(env, goals, r.start, r.shelf) == r.first_action for r in M.itertuples()], float)
    hit["shortest path"] = np.array([H15.oracle_first(env, goals, r.start, r.shelf) == r.first_action for r in M.itertuples()], float)
    fm = {}
    for k, v in hit.items():
        fm[k] = dict(mean=float(v.mean()), ci=boot(lambda i: v[i].mean(), len(v), rng),
                     by_shelf={g: float(v[(M.shelf == g).values].mean()) for g in names})
    for k in ("cls WM", "patch WM", "shortest path"):
        d = hit["LeWM"] - hit[k]
        fm[f"LeWM minus {k}"] = dict(mean=float(d.mean()), ci=boot(lambda i: d[i].mean(), len(d), rng))
    res["first_move_agreement"] = fm
    # ---- cost-to-go vs real approach seconds
    Q = D[~D.start_success].reset_index(drop=True)
    sec = Q.seconds.values
    corr = {}
    for label, j in (("LeWM cost", 1), ("LeWM predicted steps", 2)):
        vals = np.mean([[plan[s][(r.start, r.shelf)][j] for r in Q.itertuples()] for s in seeds], 0)
        corr[label] = dict(rho=float(spearmanr(vals, sec).statistic),
                           ci=boot(lambda i: spearmanr(vals[i], sec[i]).statistic, len(Q), rng), n=len(Q))
    corr["oracle grid distance"] = dict(rho=float(spearmanr(Q.oracle.values, sec).statistic), n=len(Q))
    res["costtogo_spearman"] = corr

    # ---- full episodes from the shoppers' starts: success and path overlap, per visit
    def ep_stats(ep):
        jac, ok, steps, hum = [], [], [], []
        for r in D.itertuples():
            e = ep.get((r.start, r.shelf))
            if e is None:
                continue
            hc = {(env.S.i[s], env.S.j[s]) for s in r.path}
            pc = {(env.S.i[s], env.S.j[s]) for s in e["path"]}
            jac.append(len(hc & pc) / len(hc | pc))
            ok.append(e["success"])
            steps.append(e["steps"] if e["success"] else np.nan)
            hum.append(len(r.path))
        jac, ok = np.array(jac), np.array(ok, float)
        return dict(n=len(ok), success=float(ok.mean()), success_ci=boot(lambda i: ok[i].mean(), len(ok), rng),
                    jaccard_median=float(np.median(jac)), jaccard_mean=float(jac.mean()),
                    steps_median_success=float(np.nanmedian(steps)),
                    human_states_median_same_visits=float(np.median(np.array(hum)[ok == 1])) if ok.any() else None), ok
    full = {}
    oks = {}
    for s in seeds:
        full[f"LeWM s{s}"], oks[s] = ep_stats(eps[s])
    full[f"patch WM s{SEEDS[0]} (from 15_humans)"], ok_p = ep_stats(ep_dino)
    if SEEDS[0] in oks:
        a, b = oks[SEEDS[0]], ok_p
        full["paired s7: only LeWM succeeds / only patch WM succeeds"] = [int(((a == 1) & (b == 0)).sum()),
                                                                          int(((a == 0) & (b == 1)).sum())]
    res["full_episodes_from_shopper_starts"] = full
    by_shelf = {}
    for s in seeds:
        okv = np.array([eps[s][(r.start, r.shelf)]["success"] for r in D.itertuples() if (r.start, r.shelf) in eps[s]], float)
        shv = np.array([r.shelf for r in D.itertuples() if (r.start, r.shelf) in eps[s]])
        by_shelf[f"LeWM s{s}"] = {g: float(okv[shv == g].mean()) for g in names}
    res["success_by_shelf"] = by_shelf

    out = D.drop(columns=["path"]).copy()
    for s in seeds:
        out[f"lewm_s{s}_first"] = [plan[s][(r.start, r.shelf)][0] for r in D.itertuples()]
        out[f"lewm_s{s}_success"] = [eps[s].get((r.start, r.shelf), {}).get("success", np.nan) for r in D.itertuples()]
    out.to_csv(OUT / "humans_lewm.csv", index=False)
    save_json(res, OUT / "humans_lewm.json")
    for k, v in res.items():
        print(k, v)
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
