"""Path-level human-likeness of the JEPA planner: roll out full paths from real shopper starts and compare them
with the real paths, per shopper type. Position control vs velocity control with persistence.

Visits: 33_typed_steps.py, held-out TEST days for reporting, VALIDATION days for every tuned value (lambda, a, p).
Visits with no move, and visits that start inside their planning goal, are dropped.
Planning goal: stoppers their shelf (SA / SB / SC); glancers AND passers an exit not at the end they came in
from (decision A, 2026-12-08: glancers' real windows end when they leave the grid). The shopper policy's goal
input stays as in 34 (glancers: SA or the SB/SC pair; passers: EXIT).

Planners (same strict-split JEPA world model, seeds 7/8/9, nothing retrained):
  (a) position control: wm2.Planner as in 14/28/29 (CEM, H 16, pop 128, 4 iters, 16 elites)
  (b) (a) + shared shopper policy prior: cost += lam * scale * mean_h -log pi(a_h | z_h, goal, prev). As in 29,
      except that pi is the shared JEPA-view policy of 34 (trained on train days; 29's was trained on test days)
      and the first 'previous move' is the agent's real previous move (29 used 'none').
  (c) (a) + per-type policy prior (34's separate policies, each visit scored by its own type's policy)
  (d) velocity control. The 6 actions become velocity commands: forward/back/left/right ask for one lattice step
      (0.25 m) in that direction relative to the heading, turns ask for zero velocity and rotate 22.5 deg.
      v_t = a v_{t-1} + (1 - a) v_new; continuous position p_{t+1} = p_t + v_t; the state is p snapped to the
      nearest lattice point with the current heading (a = 0 is exactly (a)'s dynamics). A snapped state with no
      view is blocked: stay, v = 0. In imagination the snapped change (di, dj in -1..1, dk in -1..1) is turned
      into its shortest sequence of the 6 primitives on an OPEN lattice (no map knowledge) and the JEPA predictor
      is run through it; 'no change' keeps the latent.
  (e) (d) at the chosen a + the better (on validation) of the (b) / (c) priors at the chosen lambda.
Baseline without a planner: persistence: keep the previous move with probability p, otherwise sample the shared
policy (p = 0 is plain policy sampling), on the real grid.
Tuning (validation, seed 7, at most N_TUNE keys): lambda for (b) and a for (d) = lowest validation ADE among values
whose goal success is within 5 points of (a); (c) reuses lambda; p = lowest validation ADE.

Time: one planner step = 1 s; real paths are resampled to 1 s (state = last state entered at or before t).
Metrics per visit (3 seeds averaged): ADE (mean distance over t in [0, max(T_gen, T_real)], shorter path held
at its end), FDE (final positions), DTW (dynamic time warping of the 1-s position series, total / real samples),
path length ratio (generated / real metres; real >= 0.25 m), steps to goal (successes), turn rate (heading
changes per metre), reversal fraction (consecutive moves that undo each other: translations > 120 deg apart, or
opposite turns), goal success. 95% CIs: 2000 bootstrap resamples of visits (seed 0).
Writes OUT/path_eval.csv, path_eval.json, path_eval_visits.pkl, figures comp765_path_examples.png and
comp765_path_smoothness.png. Run: python 36_path_eval.py"""
import importlib
import json
import time
from collections import deque

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import human_eval as HE  # noqa: E402
from dense import FIG, OUT, SEEDS, STEP_M, save_json  # noqa: E402

P29 = importlib.import_module("29_shopper_policy")
P34 = importlib.import_module("34_typed_policy")
DEV = HE.V1.DEV
N_A, NONE = 6, 6
MAX_STEPS = 40
EB = 64
LAMS = (0.05, 0.15, 0.5)
AS = (0.3, 0.5, 0.7, 0.85)
PS = (0.0, 0.25, 0.5, 0.7, 0.85)
N_TUNE = 200
N_BOOT = 2000
GROUPS = {"stopper": ["stopper"], "glancer": ["glancer"], "passer": ["passer"], "non-stopper": ["glancer", "passer"]}
OFF = np.array([0.0, 180.0, 90.0, -90.0])
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


# ================================================================ world: goals, visits
class World:
    def __init__(self, ctx):
        self.ctx, self.env = ctx, ctx.env
        S = self.env.S
        St = pd.read_pickle(OUT / "typed_steps.pkl")
        self.names = ["SA", "SB", "SC", "EXIT_FROM_S", "EXIT_FROM_N"]
        self.sets = {n: ctx.goals.sets[n] for n in ("SA", "SB", "SC")}
        self.success = {n: ctx.goals.success[n] for n in ("SA", "SB", "SC")}
        for n, v in St["exit_sets"].items():
            self.sets[n] = np.asarray(v)
            self.success[n] = np.isin(np.arange(self.env.n), v)
        ymid = St["exit_info"]["ymid"]
        D = St["D"].copy()
        D["plan_goal"] = np.where(D.type == "stopper", D.goal,
                                  np.where(S.y.values[D.start.values] <= ymid, "EXIT_FROM_S", "EXIT_FROM_N"))
        D["at_goal"] = [bool(self.success[g][s]) for g, s in zip(D.plan_goal, D.start)]
        D = D[(D.n_moves > 0) & ~D.at_goal & D.split.isin(["val", "test"])].reset_index(drop=True)
        D["pg"] = D.goal.map(P34.GOALS.index)
        D["ty"] = D.type.map(P34.TYPES.index)
        D["gi"] = D.plan_goal.map(self.names.index)
        D["key"] = list(zip(D.start, D.gi, D.pg, D.ty))
        self.D = D
        self.xy = np.c_[S.x.values, S.y.values]
        self.k = S.k.values
        self.ij = np.c_[S.i.values, S.j.values]


# ================================================================ policies (34's recipe, re-trained: 34 keeps no weights)
def train_policies(ctx, seed, Z16):
    S = pd.read_pickle(OUT / "typed_steps.pkl")
    T = P34.steps_table(ctx.env, S["D"])
    tr, va = T[T.split == "train"], T[T.split == "val"]
    shared = P34.train_policy(Z16, tr, va, True, False, seed)
    per = [P34.train_policy(Z16, tr[tr.typ == k], va[va.typ == k], True, False, seed) for k in range(3)]
    return shared, per


class Prior:
    """lam * scale * mean_h -log pi(a_h | proj(z before a_h), goal, previous move); per-episode context in self.ctx."""

    def __init__(self, pols, lam, scale, proj, per_type):
        self.pols, self.lam, self.scale, self.proj, self.per_type = pols, lam, scale, proj, per_type
        self.ctx = None

    @torch.no_grad()
    def __call__(self, acts, go, z):
        B, H = acts.shape
        pg, ty, prev0 = self.ctx
        prev = torch.cat([prev0[:, None], acts[:, :-1]], 1).reshape(-1)
        zz = self.proj(z.reshape(B * H, -1))
        g, t = pg.repeat_interleave(H), ty.repeat_interleave(H)
        if self.per_type:
            L = torch.stack([p(zz, g, prev, t) for p in self.pols])                 # 3 x BH x 6
            logits = L.gather(0, t[None, :, None].expand(1, -1, N_A))[0]
        else:
            logits = self.pols(zz, g, prev, t)
        lp = torch.log_softmax(logits, 1)
        return self.lam * self.scale * (-lp.gather(1, acts.reshape(-1, 1)).reshape(B, H)).mean(1)

    def set(self, pg, ty, prev, pop):
        r = lambda x: torch.tensor(np.repeat(x, pop), device=DEV, dtype=torch.long)  # noqa: E731
        self.ctx = (r(pg), r(ty), r(prev))


# ================================================================ velocity control
def primitive_table():
    """Shortest sequence of the 6 primitives taking (0, 0, k) to (di, dj, k + dk) on an open lattice."""
    def step(i, j, k, a):
        if a >= 4:
            return i, j, (k + (1 if a == 4 else -1)) % 16
        ang = np.radians(k * 22.5 + OFF[a])
        return i + int(round(np.cos(ang))), j + int(round(np.sin(ang))), k
    tab = {}
    for k0 in range(16):
        prev = {(0, 0, k0): None}
        q = deque([(0, 0, k0)])
        while q:
            s = q.popleft()
            if abs(s[0]) > 3 or abs(s[1]) > 3:
                continue
            for a in range(N_A):
                n = step(*s, a)
                if n not in prev:
                    prev[n] = (s, a)
                    q.append(n)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    s, seq = (di, dj, (k0 + dk) % 16), []
                    while prev[s] is not None:
                        s, a = prev[s]
                        seq.append(a)
                    tab[(k0, di, dj, dk)] = seq[::-1]
    L = max(len(v) for v in tab.values())
    T = np.full((16, 3, 3, 3, L), -1)
    for (k0, di, dj, dk), seq in tab.items():
        T[k0, di + 1, dj + 1, dk + 1, :len(seq)] = seq
    return torch.tensor(T, device=DEV), L


def vel_command(k, c, v, a):
    """New heading index and velocity after command c (numpy or torch, elementwise)."""
    lib = torch if torch.is_tensor(k) else np
    mv = c < 4
    ang = lib.deg2rad(k * 22.5 + lib.where(mv, OFF_T(lib)[lib.where(mv, c, 0)], 0.0))
    dvec = STEP_M * lib.stack([lib.round(lib.cos(ang)), lib.round(lib.sin(ang))], -1) * mv[..., None]
    k2 = (k + (c == 4).astype(int) - (c == 5).astype(int)) % 16 if lib is np else (k + (c == 4).long() - (c == 5).long()) % 16
    return k2, a * v + (1 - a) * dvec


_OFF_T = {}


def OFF_T(lib):
    if lib is np:
        return OFF
    if "t" not in _OFF_T:
        _OFF_T["t"] = torch.tensor(OFF, device=DEV, dtype=torch.float32)
    return _OFF_T["t"]


def lat_index(p):
    lib = torch if torch.is_tensor(p) else np
    return lib.floor(p / STEP_M + 0.5)


class VelPlanner:
    """Same CEM as wm2.Planner (kind 'vec'), imagining through the velocity dynamics."""

    def __init__(self, base, a, table, L, gen):
        self.Z, self.m, self.H = base.lat.Ct, base.m, base.H
        self.pop, self.iters, self.elites = base.pop, base.iters, base.elites
        self.tie, self.a, self.T, self.L, self.gen = base.tie, a, table, L, gen
        self.extra = None

    @torch.no_grad()
    def _cost(self, z, p, k, v, acts, goal_of, gt):
        B = len(z)
        out = torch.empty(B, self.H, device=DEV)
        zb = []
        ij = lat_index(p)
        for h in range(self.H):
            c = acts[:, h]
            zb.append(z)
            k2, v = vel_command(k, c, v, self.a)
            p = p + v
            ij2 = lat_index(p)
            d = (ij2 - ij).clamp(-1, 1).long() + 1
            dk = (c == 4).long() - (c == 5).long() + 1
            seq = self.T[k, d[:, 0], d[:, 1], dk]                              # B x L
            for li in range(self.L):
                m = seq[:, li] >= 0
                if m.any():
                    z = z.clone()
                    z[m] = self.m(z[m], seq[m, li])
            ij, k = ij2, k2
            for gi, g in enumerate(gt):
                mm = goal_of == gi
                if mm.any():
                    out[mm, h] = (torch.cdist(z[mm], g) ** 2).min(1).values / z.shape[1]
        self._zbefore = torch.stack(zb, 1)
        return out

    @torch.no_grad()
    def first_actions(self, states, p, v, k, goal_idx, gt):
        E = len(states)
        probs = torch.full((E, self.H, N_A), 1 / N_A, device=DEV)
        best_c = torch.full((E,), float("inf"), device=DEV)
        best_seq = torch.zeros(E, self.H, dtype=torch.long, device=DEV)
        rep = lambda x, dt=torch.float32: torch.tensor(np.repeat(x, self.pop, axis=0), device=DEV, dtype=dt)  # noqa: E731
        z0 = self.Z[rep(states, torch.long)]
        p0, v0, k0, go = rep(p), rep(v), rep(k, torch.long), rep(goal_idx, torch.long)
        for _ in range(self.iters):
            acts = torch.multinomial(probs.reshape(-1, N_A), self.pop, replacement=True, generator=self.gen)
            acts = acts.reshape(E, self.H, self.pop).permute(0, 2, 1).reshape(E * self.pop, self.H)
            d = self._cost(z0, p0, k0, v0, acts, go, gt) + self.tie
            c, _ = d.min(1)
            if self.extra is not None:
                c = c + self.extra(acts, go, self._zbefore)
            c = c.reshape(E, self.pop)
            A = acts.reshape(E, self.pop, self.H)
            o = torch.argsort(c, 1)[:, :self.elites]
            top = c.gather(1, o[:, :1])[:, 0]
            imp = top < best_c
            best_c = torch.where(imp, top, best_c)
            best_seq[imp] = A[torch.arange(E, device=DEV), o[:, 0]][imp]
            el = A.gather(1, o[..., None].expand(-1, -1, self.H))
            freq = torch.nn.functional.one_hot(el, N_A).float().mean(1)
            probs = (0.8 * freq + 0.2 * probs).clamp_min(0.01)
            probs = probs / probs.sum(-1, keepdim=True)
        return best_seq[:, 0].cpu().numpy()


# ================================================================ rollouts
def rollout(W, keys, pl, mode, prior=None, a=0.0, vp=None):
    """keys: (start, goal idx, policy goal, type). Returns {key: (path of states, one per second; success)}."""
    env = W.env
    gt = [pl._goal_tensors(W.sets[n]) for n in W.names]
    if mode == "pos":
        pl.extra = prior
    else:
        vp.extra = prior
    out = {}
    for b in range(0, len(keys), EB):
        ch = keys[b:b + EB]
        cur = np.array([k[0] for k in ch])
        gi = np.array([k[1] for k in ch])
        pg = np.array([k[2] for k in ch])
        ty = np.array([k[3] for k in ch])
        prev = np.full(len(ch), NONE)
        p = W.xy[cur].astype(np.float32).copy()
        v = np.zeros((len(ch), 2), np.float32)
        paths = [[int(s)] for s in cur]
        done = np.array([W.success[W.names[g]][s] for s, g in zip(cur, gi)])
        for _ in range(MAX_STEPS):
            act = np.where(~done)[0]
            if not len(act):
                break
            if prior is not None:
                prior.set(pg[act], ty[act], prev[act], pl.pop)
            if mode == "pos":
                acts = pl.first_actions(cur[act], gi[act], gt)
            else:
                acts = vp.first_actions(cur[act], p[act], v[act], W.k[cur[act]], gi[act], gt)
            for n, e in enumerate(act):
                c = int(acts[n])
                if mode == "pos":
                    cur[e] = env.T[cur[e], c]
                else:
                    k2, v2 = vel_command(np.array(W.k[cur[e]]), np.array(c), v[e], a)
                    p2 = p[e] + v2
                    i, j = lat_index(p2).astype(int)
                    s2 = env.lookup.get((i, j, int(k2)))
                    if s2 is None:
                        p[e], v[e] = W.xy[cur[e]], 0.0
                    else:
                        cur[e], p[e], v[e] = s2, p2, v2
                prev[e] = c
                paths[e].append(int(cur[e]))
                done[e] = W.success[W.names[gi[e]]][cur[e]]
        for e, k in enumerate(ch):
            out[k] = (paths[e], bool(done[e]))
    return out


@torch.no_grad()
def persist_rollout(W, V, pol, Z16, p, seed):
    """Policy sampling with persistence, on the real grid, one rollout per visit."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cur = V.start.values.copy()
    gi, pg, ty = V.gi.values, V.pg.values, V.ty.values
    prev = np.full(len(V), NONE)
    paths = [[int(s)] for s in cur]
    done = np.zeros(len(V), bool)
    for _ in range(MAX_STEPS):
        act = np.where(~done)[0]
        if not len(act):
            break
        t = lambda x: torch.tensor(x, device=DEV, dtype=torch.long)  # noqa: E731
        pr = torch.softmax(pol(Z16[t(cur[act])], t(pg[act]), t(prev[act]), t(ty[act])), 1).cpu().numpy()
        samp = (pr.cumsum(1) > rng.random(len(act))[:, None]).argmax(1)
        keep = (rng.random(len(act)) < p) & (prev[act] != NONE)
        a = np.where(keep, prev[act], samp)
        for n, e in enumerate(act):
            cur[e] = W.env.T[cur[e], a[n]]
            prev[e] = a[n]
            paths[e].append(int(cur[e]))
            done[e] = W.success[W.names[gi[e]]][cur[e]]
    return {vid: (paths[n], bool(done[n])) for n, vid in enumerate(V.visit_id)}


# ================================================================ metrics
def real_series(r):
    t = np.asarray(r.path_t)
    T = int(np.floor(t[-1]))
    idx = np.searchsorted(t, np.arange(T + 1), side="right") - 1
    return [r.path[i] for i in idx]


def dtw(a, b):
    n, m = len(a), len(b)
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = d[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]


def moves_of(W, path):
    """Collapsed state changes -> (metres, heading changes, reversals, pairs of consecutive moves)."""
    seq = [s for i, s in enumerate(path) if i == 0 or s != path[i - 1]]
    xy, k = W.xy[seq], W.k[seq]
    if len(seq) < 2:
        return 0.0, 0, 0, 0
    dxy = np.diff(xy, axis=0)
    dk = (np.diff(k) + 8) % 16 - 8
    metres = float(np.hypot(*dxy.T).sum())
    turns = int((dk != 0).sum())
    rev, pairs = 0, 0
    for u in range(len(dxy) - 1):
        a, b = dxy[u], dxy[u + 1]
        na, nb = np.hypot(*a), np.hypot(*b)
        pairs += 1
        if na > 0 and nb > 0 and a @ b < -0.5 * na * nb:
            rev += 1
        elif na == 0 and nb == 0 and dk[u] * dk[u + 1] < 0:
            rev += 1
    return metres, turns, rev, pairs


def visit_metrics(W, r, gen, ok):
    real = real_series(r)
    A, B = W.xy[gen], W.xy[real]
    n = max(len(A), len(B))
    pa = np.vstack([A, np.repeat(A[-1:], n - len(A), 0)])
    pb = np.vstack([B, np.repeat(B[-1:], n - len(B), 0)])
    m_g, t_g, rv_g, pr_g = moves_of(W, gen)
    m_r, _, _, _ = moves_of(W, r.path)
    return dict(ade=float(np.hypot(*(pa - pb).T).mean()), fde=float(np.hypot(*(A[-1] - B[-1]))), dtw=dtw(A, B) / len(B),
                len_ratio=m_g / m_r if m_r >= 0.25 else np.nan, steps=len(gen) - 1 if ok else np.nan, success=float(ok),
                metres=m_g, turns=t_g, rev=rv_g, pairs=pr_g)


def human_metrics(W, r):
    m, t, rv, pr = moves_of(W, r.path)
    return dict(metres=m, turns=t, rev=rv, pairs=pr, steps=float(np.floor(r.path_t[-1])))


def table(V, M):
    """M: DataFrame indexed like V with per-visit metrics. Group-level estimates + 95% bootstrap CIs over visits."""
    rng = np.random.default_rng(0)
    rows = []
    for g, types in GROUPS.items():
        idx = np.flatnonzero(V.type.isin(types).values)
        X = M.iloc[idx]
        B = rng.integers(0, len(idx), (N_BOOT, len(idx)))

        def add(name, f):
            est = f(np.arange(len(idx)))
            bs = np.array([f(b) for b in B])
            rows.append(dict(group=g, metric=name, value=float(est), lo=float(np.nanpercentile(bs, 2.5)),
                             hi=float(np.nanpercentile(bs, 97.5)), n_visits=len(idx)))
        for c in ("ade", "fde", "dtw", "success", "steps"):
            if c in X:
                v = X[c].values
                add(c, lambda b, v=v: np.nanmean(v[b]))
        if "len_ratio" in X:
            v = X.len_ratio.values
            add("len_ratio_median", lambda b, v=v: np.nanmedian(v[b]))
        mt, tu, rv, pr = (X[c].values for c in ("metres", "turns", "rev", "pairs"))
        add("turns_per_metre", lambda b: tu[b].sum() / max(mt[b].sum(), 1e-9))
        add("reversal_frac", lambda b: rv[b].sum() / max(pr[b].sum(), 1))
        add("metres", lambda b: mt[b].mean())
    return pd.DataFrame(rows)


def per_visit(W, V, res_by_seed, by="key"):
    """Average each visit's metrics over seeds."""
    out = []
    for res in res_by_seed:
        rows = [visit_metrics(W, r, *res[r.key if by == "key" else r.visit_id]) for r in V.itertuples()]
        out.append(pd.DataFrame(rows))
    return pd.concat(out).groupby(level=0).mean()          # NaN-skipping: steps = mean over seeds that succeeded


def val_ade(W, V, res):
    M = per_visit(W, V, [res])
    return float(M.ade.mean()), float(M.success.mean())


# ================================================================ main
def main():
    log(f"seeds {SEEDS} (CEM generators, policies), bootstrap 0, tuning subsample rng 0")
    ctx = HE.Ctx()
    W = World(ctx)
    V_val = W.D[W.D.split == "val"].reset_index(drop=True)
    V_te = W.D[W.D.split == "test"].reset_index(drop=True)
    tune_keys = sorted(set(V_val.key))
    if len(tune_keys) > N_TUNE:
        tune_keys = [tune_keys[i] for i in sorted(np.random.default_rng(0).choice(len(tune_keys), N_TUNE, replace=False))]
    V_tune = V_val[V_val.key.isin(set(tune_keys))].reset_index(drop=True)
    test_keys = sorted(set(V_te.key))
    log(f"val visits {len(V_val)} (tuning on {len(V_tune)} visits, {len(tune_keys)} keys); test visits {len(V_te)}, "
        f"{len(test_keys)} unique (start, goal, policy goal, type) keys; by type {V_te.type.value_counts().to_dict()}")
    table_t, L = primitive_table()
    log(f"primitive table: longest decomposition {L} primitives")

    # ---- models per seed
    M = {}
    for seed in SEEDS:
        pl, scale, Zraw = HE.load_model(ctx, "JEPA", seed)
        Z16, proj = P29.pca_latent(Zraw)
        shared, per = train_policies(ctx, seed, Z16)
        M[seed] = dict(pl=pl, scale=scale, Z16=Z16, proj=proj, shared=shared, per=per)
        log(f"seed {seed}: JEPA planner loaded, policies trained")

    def planner(seed, kind, lam=0.0, a=0.0, keys=None):
        m = M[seed]
        pl = m["pl"]
        pl.gen = torch.Generator(device=DEV).manual_seed(seed)
        prior = None
        if kind in ("shared", "per-type"):
            prior = Prior(m["per"] if kind == "per-type" else m["shared"], lam, m["scale"], m["proj"], kind == "per-type")
        if a is None:
            return rollout(W, keys, pl, "pos", prior)
        vp = VelPlanner(pl, a, table_t, L, torch.Generator(device=DEV).manual_seed(seed))
        return rollout(W, keys, pl, "vel", prior, a, vp)

    # ---- tuning on validation days (seed 7)
    s0 = SEEDS[0]
    tune = {}
    t1 = time.time()
    r = planner(s0, None, a=None, keys=tune_keys)
    tune["a_pos"] = val_ade(W, V_tune, r)
    log(f"val (a) position control: ADE {tune['a_pos'][0]:.3f} m, success {tune['a_pos'][1]:.2f}  "
        f"({time.time() - t1:.0f}s for {len(tune_keys)} keys)")
    est = (time.time() - t1) / len(tune_keys) * len(test_keys) * 3 * 5 * 1.6 / 60
    log(f"projected test rollouts: ~{est:.0f} min")
    ok_s = tune["a_pos"][1] - 0.05
    for lam in LAMS:
        tune[f"b_lam{lam}"] = val_ade(W, V_tune, planner(s0, "shared", lam=lam, a=None, keys=tune_keys))
        log(f"val (b) lam {lam}: ADE {tune[f'b_lam{lam}'][0]:.3f}, success {tune[f'b_lam{lam}'][1]:.2f}")
    ok = [lam for lam in LAMS if tune[f"b_lam{lam}"][1] >= ok_s] or [min(LAMS)]
    lam_star = min(ok, key=lambda x: tune[f"b_lam{x}"][0])
    tune["c"] = val_ade(W, V_tune, planner(s0, "per-type", lam=lam_star, a=None, keys=tune_keys))
    log(f"lam* = {lam_star}; val (c): ADE {tune['c'][0]:.3f}, success {tune['c'][1]:.2f}")
    tune["vel_a0"] = val_ade(W, V_tune, planner(s0, None, a=0.0, keys=tune_keys))
    log(f"val velocity engine a=0 (sanity, should match (a)): ADE {tune['vel_a0'][0]:.3f}, success {tune['vel_a0'][1]:.2f}")
    for a in AS:
        tune[f"d_a{a}"] = val_ade(W, V_tune, planner(s0, None, a=a, keys=tune_keys))
        log(f"val (d) a {a}: ADE {tune[f'd_a{a}'][0]:.3f}, success {tune[f'd_a{a}'][1]:.2f}")
    ok = [a for a in AS if tune[f"d_a{a}"][1] >= ok_s] or [min(AS)]
    a_star = min(ok, key=lambda x: tune[f"d_a{x}"][0])
    e_prior = "per-type" if tune["c"][0] < tune[f"b_lam{lam_star}"][0] else "shared"
    log(f"a* = {a_star}; (e) prior = {e_prior}")
    for p in PS:
        res = persist_rollout(W, V_val, M[s0]["shared"], M[s0]["Z16"], p, s0)
        tune[f"p{p}"] = val_ade_v(W, V_val, res)
        log(f"val persistence p {p}: ADE {tune[f'p{p}'][0]:.3f}, success {tune[f'p{p}'][1]:.2f}")
    p_star = min(PS, key=lambda x: tune[f"p{x}"][0])
    log(f"p* = {p_star}")

    # ---- test days, 3 seeds
    specs = {"(a) position control": dict(kind=None, a=None),
             f"(b) + shared policy (λ={lam_star})": dict(kind="shared", lam=lam_star, a=None),
             f"(c) + per-type policy (λ={lam_star})": dict(kind="per-type", lam=lam_star, a=None),
             f"(d) velocity control (a={a_star})": dict(kind=None, a=a_star),
             f"(e) velocity (a={a_star}) + {e_prior} policy": dict(kind=e_prior, lam=lam_star, a=a_star)}
    RES = {}
    for name, sp in specs.items():
        RES[name] = []
        for seed in SEEDS:
            RES[name].append(planner(seed, sp["kind"], lam=sp.get("lam", 0.0), a=sp["a"], keys=test_keys))
            log(f"test {name} seed {seed} done")
    for name, p in ((f"persistence (p={p_star}) + shared policy", p_star), ("shared policy sampling (p=0)", 0.0)):
        RES[name] = [persist_rollout(W, V_te, M[s]["shared"], M[s]["Z16"], p, s) for s in SEEDS]
    log("test rollouts done")

    tabs, PV = [], {}
    for name, res in RES.items():
        by = "visit" if name.startswith(("persistence", "shared policy")) else "key"
        PV[name] = per_visit(W, V_te, res, by)
        tabs.append(table(V_te, PV[name]).assign(planner=name))
    H = pd.DataFrame([human_metrics(W, r) for r in V_te.itertuples()])
    tabs.append(table(V_te, H).assign(planner="real shoppers"))
    T = pd.concat(tabs, ignore_index=True)[["planner", "group", "metric", "value", "lo", "hi", "n_visits"]]
    T.to_csv(OUT / "path_eval.csv", index=False)
    pd.to_pickle(dict(V=V_te, RES=RES, PV=PV, human=H, specs=specs), OUT / "path_eval_visits.pkl")
    save_json(dict(seeds=list(SEEDS), lam_star=lam_star, a_star=a_star, p_star=p_star, e_prior=e_prior,
                   tune={k: list(v) for k, v in tune.items()}, n_test_visits=len(V_te), n_test_keys=len(test_keys),
                   n_tune_visits=len(V_tune), primitive_max_len=L), OUT / "path_eval.json")
    fig_examples(W, V_te, RES, specs)
    fig_smooth(T)
    show = T[T.group.isin(["stopper", "non-stopper"]) & T.metric.isin(["ade", "dtw", "success", "turns_per_metre", "reversal_frac", "len_ratio_median"])]
    print(show.pivot_table(index="planner", columns=["group", "metric"], values="value", sort=False).round(3).to_string())
    log("done")


def val_ade_v(W, V, res):
    M = per_visit(W, V, [res], by="visit")
    return float(M.ade.mean()), float(M.success.mean())


# ================================================================ figures
def fig_examples(W, V, RES, specs):
    names = list(specs)
    pick = [names[0], names[3], names[4]]
    cols = {pick[0]: "#257de0", pick[1]: "#f47230", pick[2]: "#00b894"}
    lab = {pick[0]: "(a) position control", pick[1]: "(d) velocity control", pick[2]: "(e) velocity + policy"}
    rng = np.random.default_rng(1)
    ex = []
    for t in ("stopper", "glancer", "passer"):
        c = V[(V.type == t) & (V.n_moves >= 4)]
        c = c.iloc[(c.n_moves - c.n_moves.median()).abs().argsort().values[:30]]
        ex += list(c.iloc[rng.choice(len(c), 2, replace=False)].itertuples())
    fig, axes = plt.subplots(2, 3, figsize=(12, 9.5))
    S = W.env.S
    for ax, r in zip(axes.T.ravel(), ex):
        ax.scatter(S.x, S.y, s=2, color="#d8dde2", zorder=0)
        gs = W.sets[r.plan_goal]
        ax.scatter(S.x.values[gs], S.y.values[gs], s=14, color="#f2a600", alpha=0.35, zorder=1, lw=0)
        real = real_series(r)
        ax.plot(*W.xy[real].T, color="#222", lw=3, zorder=3, label="real shopper", solid_capstyle="round")
        for nm in pick:
            path, _ = RES[nm][0][r.key]
            xy = W.xy[path] + (pick.index(nm) - 1) * 0.03
            ax.plot(*xy.T, color=cols[nm], lw=2, zorder=4, label=lab[nm], alpha=0.9)
        ax.scatter(*W.xy[r.start], s=70, color="#222", zorder=5, marker="o", edgecolor="white", lw=1.5)
        goal = {"stopper": f"stops at {r.goal}", "glancer": f"glances at {r.goal}, leaves", "passer": "walks through"}[r.type]
        ax.set_title(f"{r.type}: {goal} ({r.n_moves} real moves)", fontsize=10, loc="left")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Real shopper paths vs generated paths from the same start (seed 7; yellow = goal area, dot = start)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIG / "comp765_path_examples.png", dpi=150)


def fig_smooth(T):
    order = [p for p in T.planner.unique() if p != "real shoppers"]
    groups = ["stopper", "glancer", "passer"]
    metrics = [("turns_per_metre", "heading changes per metre"), ("reversal_frac", "share of moves that undo the previous one")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
    for r, (m, lab) in enumerate(metrics):
        for c, g in enumerate(groups):
            ax = axes[r, c]
            X = T[(T.metric == m) & (T.group == g)].set_index("planner")
            hu = X.loc["real shoppers"]
            ax.axvspan(hu.lo, hu.hi, color="#c9ced3", alpha=0.6, lw=0)
            ax.axvline(hu.value, color="#222", lw=1.5)
            y = np.arange(len(order))[::-1]
            ax.errorbar(X.loc[order, "value"], y, xerr=[X.loc[order, "value"] - X.loc[order, "lo"], X.loc[order, "hi"] - X.loc[order, "value"]],
                        fmt="o", color="#257de0", ms=7, lw=2, mec="white", mew=1.2)
            ax.set_yticks(y, order, fontsize=8.5)
            ax.set_xlim(left=0)
            if r == 0:
                ax.set_title(f"{g}s (n={int(hu.n_visits)})", fontsize=11, loc="left")
            ax.set_xlabel(lab, fontsize=9)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="x", color="#e3e7ea")
    fig.suptitle("Smoothness of generated paths vs real shoppers (black line and grey band = real shoppers, 95% CI)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "comp765_path_smoothness.png", dpi=150)


if __name__ == "__main__":
    main()
