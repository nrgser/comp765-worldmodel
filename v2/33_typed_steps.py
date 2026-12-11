"""Typed policies, step 1: grid step data for stoppers, glancers AND passers, in every split.

Same rule as 15_humans (v1 05_humans visit window and entry test, then the dense-grid snap), vectorised and
applied to every visit in rows.pkl.gz instead of only test-split stoppers:
  * on-grid = a 1 Hz row within 0.5 m of an old (0.5 m) cell centre and with view coverage (cover > 0);
    the window starts at the first on-grid row
  * stoppers end at their first HMM 'engaging' row at or after the start (as in 15); glancers and passers never
    stop at the shelf, so their window ends at their LAST on-grid row
  * each row snaps to the nearest dense lattice point within 0.25 m, then the valid yaw closest to the head
    direction; consecutive repeats are collapsed; each change of state is mapped to one of the 6 actions
Goals (decision 1A, 2026-12-07): stoppers keep SA / SB / SC (SB vs SC from y at the engaging row, as in 15);
glancers get what their label records, SA or the pair 'SB/SC' (the label does not say which of SB, SC);
passers get 'EXIT'. Exit cells are defined from the data in exit_sets(): see its docstring.
Splits: the day-level train / val / test split already in rows.pkl.gz (decision 2A); no day is in two splits.

Check: the test-split stoppers must reproduce humans_v2.pkl (15_humans) state for state; the script asserts it.
Writes OUT/typed_steps.pkl (visits + exit sets) and OUT/typed_steps_summary.csv. Run: python 33_typed_steps.py"""
import time

import numpy as np
import pandas as pd

from wm2 import DenseEnv, Goals, angdiff  # noqa: I001
from dense import C, OUT
import common as V1
import importlib

H1 = importlib.import_module("05_humans")
H15 = importlib.import_module("15_humans")
TYPE = {"st22": "stopper", "st23": "stopper", "glancer": "glancer", "passer": "passer"}
EXIT_MIN_SHARE = 0.01          # a lattice point is an exit point if >= 1% of train passers end there
SEED = 0                        # nothing random here; logged for completeness


def nearest(px, py, x, y, chunk=4096):
    """Index of and distance to the nearest of the points (px, py) for every (x, y); ties -> first index (as argmin)."""
    idx, dist = np.empty(len(x), int), np.empty(len(x))
    for b in range(0, len(x), chunk):
        d = np.hypot(px[None] - x[b:b + chunk, None], py[None] - y[b:b + chunk, None])
        idx[b:b + chunk] = d.argmin(1)
        dist[b:b + chunk] = d[np.arange(len(d)), idx[b:b + chunk]]
    return idx, dist


class Snapper:
    def __init__(self, env):
        S = env.S
        first = S.groupby(["i", "j"], sort=False).head(1).set_index(["i", "j"])
        self.px = np.array([first.x[p] for p in env.points])
        self.py = np.array([first.y[p] for p in env.points])
        self.tab = np.full((len(env.points), 16), -1)                     # state per (point, yaw slot), S sorted by k
        self.yaw = np.full((len(env.points), 16), np.nan)
        pos = {p: n for n, p in enumerate(env.points)}
        cnt = np.zeros(len(env.points), int)
        for s, (i, j, yw) in enumerate(zip(S.i, S.j, S.yaw_deg)):
            n = pos[(i, j)]
            self.tab[n, cnt[n]], self.yaw[n, cnt[n]] = s, yw
            cnt[n] += 1
        old = V1.Env()
        oc = np.array([[old.S.x[old.S.ci.eq(ci) & old.S.cj.eq(cj)].iloc[0], old.S.y[old.S.ci.eq(ci) & old.S.cj.eq(cj)].iloc[0]]
                       for ci, cj in old.cells])
        self.ox, self.oy = oc[:, 0], oc[:, 1]

    def on_grid(self, x, y):
        return nearest(self.ox, self.oy, x, y)[1] <= H1.SNAP_M

    def snap(self, x, y, head):
        n, d = nearest(self.px, self.py, x, y)
        yw = self.yaw[n]
        dif = np.where(np.isnan(yw), np.inf, angdiff(np.nan_to_num(yw), head[:, None]))
        st = self.tab[n, dif.argmin(1)]
        st[d > H15.SNAP_M] = -1
        return st


def build(env, sn, rows):
    """One record per visit with an on-grid window; columns as humans_v2 plus group / type / goal / split / rows."""
    R = rows.sort_values(["visit_id", "t"]).reset_index(drop=True)
    head_all = np.degrees(np.arctan2(R.head_sin.values, R.head_cos.values)) % 360
    on_all = sn.on_grid(R.x.values, R.y.values) & (R.cover.values > 0)
    st_all = sn.snap(R.x.values, R.y.values, head_all)
    out = []
    starts = np.r_[0, np.flatnonzero(R.visit_id.values[1:] != R.visit_id.values[:-1]) + 1, len(R)]
    for a, b in zip(starts[:-1], starts[1:]):
        on = on_all[a:b]
        if not on.any():
            continue
        g = R.group.values[a]
        i0 = int(np.argmax(on))
        if TYPE[g] == "stopper":
            eng = np.flatnonzero(R.state.values[a:b] == "engaging")
            i1 = eng[eng >= i0]
            if not len(i1):
                continue
            i1 = int(i1[0])
            y1 = R.y.values[a + i1]
            goal = "SA" if g == "st22" else ("SB" if y1 > H1.S2_S3_SPLIT_Y else "SC")
        else:
            i1 = int(np.flatnonzero(on)[-1])
            goal = ("SA" if str(R.src_key.values[a]) == "22" else "SB/SC") if g == "glancer" else "EXIT"
        t = R.t.values
        win = st_all[a + i0:a + i1 + 1]
        tw = t[a + i0:a + i1 + 1] - t[a + i0]
        keep = win >= 0
        sq, ts = win[keep].astype(int), tw[keep]
        new = np.r_[True, sq[1:] != sq[:-1]] if len(sq) else np.zeros(0, bool)
        seq, path_t = [int(s) for s in sq[new]], [float(x) for x in ts[new]]   # path_t: seconds since window start
        if not seq:
            continue
        out.append(dict(visit_id=R.visit_id.values[a], group=g, type=TYPE[g], src_key=str(R.src_key.values[a]), goal=goal,
                        split=R.split.values[a], date=R.date.values[a], is_buyer=bool(R.is_buyer.values[a]),
                        seconds=float(t[a + i1] - t[a + i0]), row0=int(R.row.values[a + i0]), row1=int(R.row.values[a + i1]),
                        start=seq[0], end=seq[-1], path=seq, path_t=path_t,
                        first_action=H15.move_to_action(env, seq[0], seq[1]) if len(seq) > 1 else -1))
    return pd.DataFrame(out)


EXIT_S_MAX_Y, EXIT_N_MIN_Y = -1.5, 1.75   # exit points split into the south end / north end / east edge between


def exit_sets(env, D):
    """Exit points = lattice points (i, j) where >= EXIT_MIN_SHARE of TRAIN-split passers' snapped paths end (the
    last second on the grid). They lie in three places: the south end of the aisle (y <= -1.5 m), the north end
    (y >= 1.75 m) and the east edge in between (x 7.5-8, where people step off the covered grid). Shoppers enter at
    the south-west (y < 0) or the north-west (y > 2) corner, so 'leave the aisle' for planning = reach any exit point
    NOT at the end you came in from: EXIT_FROM_S = north + east points for passers whose path starts at y < ymid,
    EXIT_FROM_N = south + east points otherwise. Exit states = every yaw at an exit point (no facing needed).
    For the policy the goal is a single one-hot 'EXIT'."""
    S = env.S
    tr = D[(D.type == "passer") & (D.split == "train") & (D.path.map(len) > 1)]
    ends = pd.Series([(S.i[s], S.j[s]) for s in tr.end]).value_counts(normalize=True)
    pts = [p for p, v in ends.items() if v >= EXIT_MIN_SHARE]
    pij = list(zip(S.i, S.j))
    py = {p: float(S.y[pij.index(p)]) for p in pts}
    part = {"south": {p for p in pts if py[p] <= EXIT_S_MAX_Y}, "north": {p for p in pts if py[p] >= EXIT_N_MIN_Y}}
    part["east"] = set(pts) - part["south"] - part["north"]
    ymid = (S.y.min() + S.y.max()) / 2
    sets = {nm: np.array([s for s, p in enumerate(pij) if p in P])
            for nm, P in (("EXIT_FROM_S", part["north"] | part["east"]), ("EXIT_FROM_N", part["south"] | part["east"]))}
    info = dict(min_share=EXIT_MIN_SHARE, n_train_passers=len(tr), ymid=float(ymid), share_covered=float(ends[pts].sum()),
                share_by_part={k: float(ends[list(v)].sum()) for k, v in part.items()},
                points={k: sorted((int(i), int(j)) for i, j in v) for k, v in part.items()})
    return sets, info, ymid


def main():
    t0 = time.time()
    print(f"seed {SEED} (deterministic script)", flush=True)
    env = DenseEnv()
    goals = Goals(env)
    sn = Snapper(env)
    rows = pd.read_pickle(C.ROWS_PKL)
    D = build(env, sn, rows)
    print(f"{len(D)} visits with an on-grid window, {time.time() - t0:.0f}s", flush=True)

    # ---- check against 15_humans (test-split stoppers)
    ref = pd.read_pickle(OUT / "humans_v2.pkl")["D"].set_index("visit_id")
    mine = D[(D.type == "stopper") & (D.split == "test")].set_index("visit_id")
    assert set(mine.index) == set(ref.index), (len(mine), len(ref), len(set(mine.index) ^ set(ref.index)))
    bad = [v for v in ref.index if list(ref.path[v]) != mine.path[v] or ref.shelf[v] != mine.goal[v]]
    assert not bad, f"{len(bad)} visits differ from humans_v2, e.g. {bad[:3]}"
    print(f"check passed: {len(ref)} test-split stopper visits identical to humans_v2.pkl", flush=True)

    sets, info, ymid = exit_sets(env, D)
    print(f"exit points: {info}", flush=True)
    succ = {g: goals.success[g] for g in goals.sets}
    succ["SB/SC"] = succ["SB"] | succ["SC"]
    ex = {nm: np.isin(np.arange(env.n), v) for nm, v in sets.items()}
    D["plan_goal"] = D.goal
    pas = D.type == "passer"
    D.loc[pas, "plan_goal"] = np.where(env.S.y.values[D.loc[pas, "start"].values] <= ymid, "EXIT_FROM_S", "EXIT_FROM_N")
    D["start_success"] = [bool({**succ, **ex}[g][s]) for g, s in zip(D.plan_goal, D.start)]
    D["n_moves"] = D.path.map(len) - 1

    summ = (D.assign(has_move=D.n_moves > 0)
            .groupby(["type", "split"]).agg(visits=("visit_id", "size"), with_a_move=("has_move", "sum"),
                                            moves=("n_moves", "sum"), start_at_goal=("start_success", "sum"),
                                            median_moves=("n_moves", "median"), median_seconds=("seconds", "median"),
                                            days=("date", "nunique")).reset_index())
    summ.to_csv(OUT / "typed_steps_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(D.groupby(["type", "goal"]).size().to_string())
    pd.to_pickle(dict(D=D, exit_sets=sets, exit_info=info, seed=SEED), OUT / "typed_steps.pkl")
    print(f"wrote {OUT / 'typed_steps.pkl'}; done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
