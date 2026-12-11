"""Sensitivity run for 36_path_eval.py: velocity control at a = 0.5 on test days.

Why: 36's tuning rule (lowest validation ADE with success within 5 points of (a)) picked a* = 0.3, which is
a no-op. With a <= 0.3 the carried-over velocity after a change of direction sums to at most
0.25 * (a + a^2 + ...) = 0.107 m < 0.125 m (half a lattice step), so the snapped paths equal a = 0 and test rows
(d) / (e) of 36 are exact copies of (a) / (b). a = 0.5 is the smallest grid value that changes paths and it met
the success constraint on validation (0.71 vs 0.71), so it is reported here as a labelled sensitivity row,
NOT as a tuned choice (its validation ADE was worse: 1.525 vs 1.410 m).

Nothing in 36 is modified; its functions are imported. Same seeds 7/8/9, same test keys, lambda* from 36's json.
Writes path_eval_sensitivity.csv (new rows) and path_eval_combined.csv (36's table without the duplicate rows,
plus these), and redraws comp765_path_examples.png ((a) vs (d, a=0.5) vs (e, a=0.5)) and
comp765_path_smoothness.png from the combined table.
"""
import importlib
import json
import time

import pandas as pd
import torch

P36 = importlib.import_module("36_path_eval")
HE, P29, OUT = P36.HE, P36.P29, P36.OUT
A_SENS = 0.5
T0 = time.time()


def log(s):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {s}", flush=True)


def main():
    J = json.load(open(OUT / "path_eval.json"))
    lam = J["lam_star"]
    old = pd.read_pickle(OUT / "path_eval_visits.pkl")
    ctx = HE.Ctx()
    W = P36.World(ctx)
    V_te = W.D[W.D.split == "test"].reset_index(drop=True)
    test_keys = sorted(set(V_te.key))
    assert len(V_te) == len(old["V"]), "test visits differ from 36's run"
    table_t, L = P36.primitive_table()
    RES = {f"(d) velocity control (a={A_SENS})": [], f"(e) velocity (a={A_SENS}) + shared policy": []}
    for seed in P36.SEEDS:
        pl, scale, Zraw = HE.load_model(ctx, "JEPA", seed)
        Z16, proj = P29.pca_latent(Zraw)
        shared, _ = P36.train_policies(ctx, seed, Z16)
        for name, prior in ((f"(d) velocity control (a={A_SENS})", None),
                            (f"(e) velocity (a={A_SENS}) + shared policy", P36.Prior(shared, lam, scale, proj, False))):
            pl.gen = torch.Generator(device=P36.DEV).manual_seed(seed)
            vp = P36.VelPlanner(pl, A_SENS, table_t, L, torch.Generator(device=P36.DEV).manual_seed(seed))
            RES[name].append(P36.rollout(W, test_keys, pl, "vel", prior, A_SENS, vp))
            log(f"test {name} seed {seed} done")

    new = []
    for name, res in RES.items():
        new.append(P36.table(V_te, P36.per_visit(W, V_te, res, "key")).assign(planner=name))
    N = pd.concat(new, ignore_index=True)[["planner", "group", "metric", "value", "lo", "hi", "n_visits"]]
    N.to_csv(OUT / "path_eval_sensitivity.csv", index=False)

    T = pd.read_csv(OUT / "path_eval.csv")
    drop = [p for p in T.planner.unique() if p.startswith(("(d)", "(e)", "persistence"))]   # exact duplicates
    C = pd.concat([T[~T.planner.isin(drop)], N], ignore_index=True)
    order = [p for p in T.planner.unique() if p.startswith(("(a)", "(b)", "(c)"))] + list(RES) + \
            ["shared policy sampling (p=0)", "real shoppers"]
    C["planner"] = pd.Categorical(C.planner, order, ordered=True)
    C = C.sort_values(["planner", "group", "metric"]).reset_index(drop=True)
    C["planner"] = C.planner.astype(str)
    C.to_csv(OUT / "path_eval_combined.csv", index=False)

    allres = {k: v for k, v in old["RES"].items() if k not in drop}
    allres.update(RES)
    specs = {k: None for k in order if k in allres}
    names = list(specs)          # fig_examples draws names[0], [3], [4] = (a), (d a=0.5), (e a=0.5)
    assert names[3].startswith("(d)") and names[4].startswith("(e)")
    P36.fig_examples(W, V_te, allres, specs)
    P36.fig_smooth(C)
    show = C[C.group.isin(["stopper", "non-stopper"]) & C.metric.isin(["ade", "fde", "dtw", "success", "turns_per_metre", "reversal_frac"])]
    print(show.pivot_table(index="planner", columns=["group", "metric"], values="value", sort=False).round(3).to_string())
    log("done")


if __name__ == "__main__":
    main()
