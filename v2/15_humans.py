"""v2 step 4: shoppers vs planner with fairer metrics, on the same 1,323 test-day stopper visits as v1.

Visits and their approach window (aisle entry -> first HMM 'engaging' second) are selected with v1's rule
(05_humans), then each 1 Hz row is snapped to the dense grid (nearest lattice point with a view within
0.25 m, then the nearest valid yaw to the head direction).
  * first-move agreement: planner's first action vs the shopper's first snapped move, vs random,
    'toward shelf' and shortest-path baselines (bootstrap CIs over visits)
  * Spearman correlation of the model's predicted cost-to-go at the shopper's start with the shopper's
    real approach seconds (bootstrap CI), with the oracle grid distance as the reference
  * path overlap (cell Jaccard) of full planner episodes, secondary"""
import importlib
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from wm2 import ACTIONS, DenseEnv, Goals, Latents, N_A, Planner, angdiff  # noqa: I001
from dense import C, FAST, OUT, SEEDS, save_json
import common as V1

H1 = importlib.import_module("05_humans")
T13 = importlib.import_module("13_train")
SNAP_M = 0.25
N_BOOT = 1000
USE_SEEDS = SEEDS[:1] if FAST else SEEDS


def v1_visits():
    """Same visit selection and approach window as v1 05_humans (old 0.5 m env for the entry test)."""
    old = V1.Env()
    rows = pd.read_pickle(C.ROWS_PKL)
    R = rows[(rows.split == "test") & rows.group.isin(["st22", "st23"])].sort_values(["visit_id", "t"])
    out = []
    for vid, d in R.groupby("visit_id", sort=False):
        head = np.degrees(np.arctan2(d.head_sin.values, d.head_cos.values)) % 360
        st = H1.snap(old, d.x.values, d.y.values, head)
        on = (st >= 0) & (d.cover.values > 0)
        eng = np.where(d.state.values == "engaging")[0]
        if not on.any() or not len(eng):
            continue
        i0 = int(np.argmax(on))
        i1 = eng[eng >= i0]
        if not len(i1):
            continue
        i1 = int(i1[0])
        g = d.group.iloc[0]
        shelf = "SA" if g == "st22" else ("SB" if d.y.values[i1] > H1.S2_S3_SPLIT_Y else "SC")
        out.append(dict(visit_id=vid, shelf=shelf, is_buyer=bool(d.is_buyer.iloc[0]), date=d.date.iloc[0],
                        seconds=float(d.t.values[i1] - d.t.values[i0]),
                        x=d.x.values[i0:i1 + 1], y=d.y.values[i0:i1 + 1], head=head[i0:i1 + 1]))
    return out


def snap_dense(env, x, y, head):
    S = env.S
    pts = np.array([(S.x[S.i.eq(i) & S.j.eq(j)].iloc[0], S.y[S.i.eq(i) & S.j.eq(j)].iloc[0]) for i, j in env.points])
    d = np.hypot(pts[:, 0][None] - x[:, None], pts[:, 1][None] - y[:, None])
    jn = d.argmin(1)
    out = np.full(len(x), -1)
    for r, (jj, h) in enumerate(zip(jn, head)):
        if d[r, jj] > SNAP_M:
            continue
        i, j = env.points[jj]
        cand = np.where((S.i == i) & (S.j == j))[0]
        out[r] = cand[angdiff(S.yaw_deg.values[cand], h).argmin()]
    return out


def move_to_action(env, s0, s1):
    """Map the first snapped change s0 -> s1 to one of the 6 actions."""
    hit = [a for a in range(N_A) if env.T[s0, a] == s1 and s1 != s0]
    if hit:
        return hit[0]
    S = env.S
    if (S.i[s0], S.j[s0]) == (S.i[s1], S.j[s1]):
        dy = (S.yaw_deg[s1] - S.yaw_deg[s0] + 180) % 360 - 180
        return 4 if dy > 0 else 5
    ang = np.degrees(np.arctan2(S.y[s1] - S.y[s0], S.x[s1] - S.x[s0]))
    rel = (ang - S.yaw_deg[s0] + 180) % 360 - 180
    return int(np.argmin([abs(rel), abs(abs(rel) - 180), abs(rel - 90), abs(rel + 90)]))


def toward_shelf(env, goals, s, g):
    """Move that most reduces the straight-line distance to the goal set; if none does, turn toward facing."""
    S = env.S
    gxy = np.c_[S.x[goals.sets[g]], S.y[goals.sets[g]]]

    def dist(st):
        return np.hypot(gxy[:, 0] - S.x[st], gxy[:, 1] - S.y[st]).min()
    d0 = dist(s)
    dm = [dist(env.T[s, a]) if env.T[s, a] != s else np.inf for a in range(4)]
    if min(dm) < d0 - 1e-6:
        return int(np.argmin(dm))
    dy = (goals.facing[g] - S.yaw_deg[s] + 180) % 360 - 180
    return 4 if dy > 0 else 5


def oracle_first(env, goals, s, g):
    """A shortest-path first action (ties: first in action order)."""
    d = goals.dist[g]
    for a in range(N_A):
        if d[env.T[s, a]] == d[s] - 1:
            return a
    return 0


def boot_ci(fn, n, rng):
    vals = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def main():
    t0 = time.time()
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    names = list(goals.sets)
    visits = v1_visits()
    print(f"{len(visits)} visits (v1 selection), {time.time() - t0:.0f}s", flush=True)

    rec = []
    for v in visits:
        st = snap_dense(env, v["x"], v["y"], v["head"])
        seq = [s for s in st if s >= 0]
        seq = [s for k, s in enumerate(seq) if k == 0 or s != seq[k - 1]]
        if not seq:
            continue
        first = move_to_action(env, seq[0], seq[1]) if len(seq) > 1 else -1
        rec.append(dict(visit_id=v["visit_id"], shelf=v["shelf"], is_buyer=v["is_buyer"], seconds=v["seconds"],
                        start=int(seq[0]), path=seq, first_action=first,
                        oracle=float(goals.dist[v["shelf"]][seq[0]]),
                        start_success=bool(goals.success[v["shelf"]][seq[0]])))
    D = pd.DataFrame(rec)
    print(f"{len(D)} visits snapped to the dense grid; {int((D.first_action >= 0).sum())} with a first move", flush=True)

    # ---- planner first action + predicted cost-to-go, per unique (start, shelf), per model and seed
    if FAST:
        D = D.head(60)
    keys = sorted(set(zip(D.start, D.shelf)))
    ks = np.array([k[0] for k in keys])
    kg = np.array([names.index(k[1]) for k in keys])
    tr = np.load(OUT / "trans_interp_train.npy")
    plan = {}
    for seed in (SEEDS[:1] if FAST else SEEDS):
        for kind in ("cls", "patch"):
            m = T13.load_or_train_cls(lat, tr, "interp", seed) if kind == "cls" else T13.load_or_train_patch(lat, tr, "interp", seed)
            if kind == "patch":
                m.half().eval()
            gen = torch.Generator(device=V1.DEV).manual_seed(seed)
            pl = Planner(lat, kind, m, H=16, gen=gen)
            gt = [pl._goal_tensors(goals.sets[n]) for n in names]
            A, Cst, Tst = [], [], []
            for b in range(0, len(keys), 32):
                a, c, t = pl.first_actions(ks[b:b + 32], kg[b:b + 32], gt, return_cost=True)
                A.append(a)
                Cst.append(c)
                Tst.append(t)
            plan[(kind, seed)] = dict(zip(keys, zip(np.concatenate(A), np.concatenate(Cst), np.concatenate(Tst))))
            print(f"  planned {len(keys)} starts, {kind} s{seed}, {time.time() - t0:.0f}s", flush=True)
            del m, pl
            torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    M = D[(D.first_action >= 0) & ~D.start_success].reset_index(drop=True)
    res = dict(n_visits=len(D), n_first_move=len(M), first_action_dist={ACTIONS[a]: int((M.first_action == a).sum()) for a in range(N_A)})
    agree = {}
    for kind in ("cls", "patch"):
        hits = np.mean([[plan[(kind, s)][(r.start, r.shelf)][0] == r.first_action for r in M.itertuples()] for s in USE_SEEDS], 0)
        agree[f"{kind} WM"] = hits
    agree["toward shelf"] = np.array([toward_shelf(env, goals, r.start, r.shelf) == r.first_action for r in M.itertuples()], float)
    agree["shortest path"] = np.array([oracle_first(env, goals, r.start, r.shelf) == r.first_action for r in M.itertuples()], float)
    agree["random (1/6)"] = np.full(len(M), 1 / N_A)
    res["first_move_agreement"] = {k: dict(mean=float(v.mean()), ci=boot_ci(lambda i: v[i].mean(), len(v), rng),
                                           by_shelf={g: float(v[(M.shelf == g).values].mean()) for g in names})
                                   for k, v in agree.items()}
    # ---- cost-to-go vs real approach seconds (visits not already at the shelf)
    Q = D[~D.start_success].reset_index(drop=True)
    corr = {}
    for label, vals in [(f"{k} WM cost", np.mean([[plan[(k, s)][(r.start, r.shelf)][1] for r in Q.itertuples()] for s in USE_SEEDS], 0))
                        for k in ("cls", "patch")] + \
                       [(f"{k} WM predicted steps", np.mean([[plan[(k, s)][(r.start, r.shelf)][2] for r in Q.itertuples()] for s in USE_SEEDS], 0))
                        for k in ("cls", "patch")] + [("oracle grid distance", Q.oracle.values)]:
        sec = Q.seconds.values
        rho = spearmanr(vals, sec).statistic
        corr[label] = dict(rho=float(rho), ci=boot_ci(lambda i: spearmanr(vals[i], sec[i]).statistic, len(Q), rng), n=len(Q))
    res["costtogo_spearman"] = corr

    # ---- full planner episodes from unique starts (patch WM, seed 7) for path overlap
    m = T13.load_or_train_patch(lat, tr, "interp", SEEDS[0])
    m.half().eval()
    pl = Planner(lat, "patch", m, H=16, gen=torch.Generator(device=V1.DEV).manual_seed(SEEDS[0]))
    uk = [(int(s), g) for s, g in keys if not goals.success[g][s]]
    ep = {(r["start"], r["goal"]): r for r in pl.run(env, goals, uk, 40)}
    jac, psucc, psteps = [], [], []
    for r in D.itertuples():
        e = ep.get((r.start, r.shelf))
        if e is None:
            continue
        hc = {(env.S.i[s], env.S.j[s]) for s in r.path}
        pc = {(env.S.i[s], env.S.j[s]) for s in e["path"]}
        jac.append(len(hc & pc) / len(hc | pc))
        psucc.append(e["success"])
        psteps.append(e["steps"])
    res["overlap_jaccard_median"] = float(np.median(jac))
    res["overlap_jaccard_mean"] = float(np.mean(jac))
    res["planner_success_from_shopper_starts"] = float(np.mean(psucc))
    res["approach_seconds_median"] = float(D.seconds.median())
    res["approach_seconds_mean"] = float(D.seconds.mean())
    res["shopper_snapped_states_median"] = float(D.path.map(len).median())
    res["by_shelf_n"] = D.shelf.value_counts().to_dict()
    D.drop(columns=["path"]).to_csv(OUT / "humans_v2.csv", index=False)
    pd.to_pickle(dict(D=D, plan=plan, episodes=ep), OUT / "humans_v2.pkl")
    save_json(res, OUT / "humans_v2.json")
    for k, v in res.items():
        print(k, v)
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
