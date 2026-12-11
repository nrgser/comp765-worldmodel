"""COMP 765 v2 core: dense grid environment, splits, goal sets, geometric success, latents,
rollout evaluation and a CEM-MPC planner batched across episodes.

Architectures and training loops are the v1 ones (common.Predictor / ClsMLP / train_patch / train_cls)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from dense import FEATURES_NPZ, MAPS_NPZ, N_YAW, VIEWS_CSV, hp  # noqa: I001  (sets sys.path for common)
import common as V1

DEV = V1.DEV
ACTIONS = ("forward", "back", "left", "right", "turn+22.5", "turn-22.5")
N_A = 6
SHELVES = {"SA": None, "SB": None, "SC": None}  # private layout keys         # hp.TARGETS keys
SHELF_CAT = {"SA": "lerf_query_a", "SB": "lerf_query_b", "SC": "lerf_query_b"}
FEAT_COS = 0.9                                         # v1 success rule, kept as the secondary number
YAW_GOAL, YAW_OK = 22.5, 45.0                          # goal-set yaw tolerance, success yaw tolerance


def angdiff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


# ================================================================ environment
class DenseEnv:
    """States = valid dense renders (lattice point i, j at 0.25 m; yaw k of 16). Moves go one lattice step
    along the yaw rounded to the 8 compass directions; turns are +-22.5 deg; a move into a missing view is
    blocked (s' = s)."""

    def __init__(self):
        S = pd.read_csv(VIEWS_CSV)
        f = np.load(FEATURES_NPZ, allow_pickle=True)
        order = {v: r for r, v in enumerate(f["view"])}
        S = S[S.view.isin(order)].copy()
        S["frow"] = S.view.map(order)
        S["k"] = (np.round(S.yaw_deg / (360 / N_YAW)).astype(int)) % N_YAW
        S = S.sort_values(["i", "j", "k"]).reset_index(drop=True)
        self.S, self.n = S, len(S)
        self.lookup = {(i, j, k): s for s, (i, j, k) in enumerate(zip(S.i, S.j, S.k))}
        self.points = sorted(set(zip(S.i, S.j)))
        self.T = np.array([[self._step(s, a) for a in range(N_A)] for s in range(self.n)])
        self.valid = self.T != np.arange(self.n)[:, None]
        rows = np.repeat(np.arange(self.n), N_A)
        G = csr_matrix((np.ones(len(rows)), (rows, self.T.ravel())), shape=(self.n, self.n))
        D = shortest_path(G, method="D", directed=True, unweighted=True)
        self.D = np.where(np.isinf(D), -1, D).astype(np.int32)

    def _step(self, s, a):
        r = self.S.iloc[s]
        if a >= 4:
            return self.lookup.get((r.i, r.j, (r.k + (1 if a == 4 else -1)) % N_YAW), s)
        ang = np.radians(r.yaw_deg + (0, 180, 90, -90)[a])
        return self.lookup.get((r.i + int(round(np.cos(ang))), r.j + int(round(np.sin(ang))), r.k), s)

    def xy(self, s):
        return float(self.S.x[s]), float(self.S.y[s])

    def name(self, s):
        return self.S.view[s]


# ================================================================ splits
def splits(env: DenseEnv, extrap_frac=0.2):
    """interp: test points have odd i AND odd j, so each is ringed by training points.
    extrap: a contiguous block at the low-y (south) end of the aisle holding ~extrap_frac of the states."""
    S = env.S
    interp = ((S.i % 2) == 1) & ((S.j % 2) == 1)
    ys = np.sort(S.y.unique())
    cum = np.array([(S.y <= y).mean() for y in ys])
    y_cut = ys[np.argmin(np.abs(cum - extrap_frac))]
    extrap = S.y <= y_cut
    return {"interp": interp.values, "extrap": extrap.values, "extrap_y_cut": float(y_cut)}


def transitions(env: DenseEnv, test_mask):
    tr = np.array([(s, a, env.T[s, a]) for s in range(env.n) for a in range(N_A)])
    te = test_mask[tr[:, 0]]
    return tr[~te], tr[te]


# ================================================================ goal sets and success
class Goals:
    """Goal set per shelf = states at the stopper position (0 < off <= hp.STOP_NEAR_M in front of the face,
    within its ends +- hp.END_MARGIN_M) with yaw within 22.5 deg of facing it. Geometric success = a point
    within one lattice step (8-neighbourhood) of a goal-set point, with yaw within 45 deg of facing."""

    def __init__(self, env: DenseEnv, lat=None):
        _, polys, heights = hp.load_layout()
        S = env.S
        self.sets, self.success, self.facing, self.dist = {}, {}, {}, {}
        for name, key in SHELVES.items():
            T = hp.Target(key, polys, heights)
            al, off, _ = T.coords(S.x.values, S.y.values)
            inward = T.ref.inward
            face = float(np.degrees(np.arctan2(inward[1], inward[0])) % 360)
            front = (off > 0) & (off <= hp.STOP_NEAR_M) & (al >= -hp.END_MARGIN_M) & (al <= T.L + hp.END_MARGIN_M)
            gset = np.where(front & (angdiff(S.yaw_deg, face) <= YAW_GOAL))[0]
            gpts = set(zip(S.i[gset], S.j[gset]))
            near = np.array([any((i + di, j + dj) in gpts for di in (-1, 0, 1) for dj in (-1, 0, 1))
                             for i, j in zip(S.i, S.j)])
            succ = near & (angdiff(S.yaw_deg, face) <= YAW_OK)
            self.sets[name], self.success[name], self.facing[name] = gset, succ, face
            Dm = env.D[:, succ].astype(float)
            Dm[Dm < 0] = np.inf
            self.dist[name] = Dm.min(1)                     # oracle moves to the success set
        if lat is not None:
            self.feat_success = {n: (lat.cos[:, g].max(1) >= FEAT_COS) | self.success_state(n)
                                 for n, g in self.sets.items()}

    def success_state(self, name):
        return self.success[name]


# ================================================================ latents
class Latents:
    def __init__(self, env: DenseEnv):
        f = np.load(FEATURES_NPZ, allow_pickle=True)
        rows = env.S.frow.values
        P = f["patches"][rows].astype(np.float32)
        self.mu, self.sd = P.reshape(-1, 384).mean(0), P.reshape(-1, 384).std(0) + 1e-6
        self.P = (P - self.mu) / self.sd
        cls = f["cls"][rows].astype(np.float32)
        self.cls_raw = cls
        self.cmu, self.csd = cls.mean(0), cls.std(0) + 1e-6
        self.cls = (cls - self.cmu) / self.csd
        cn = cls / np.linalg.norm(cls, axis=1, keepdims=True)
        self.cos = cn @ cn.T
        self.Pt = torch.tensor(self.P, device=DEV)
        self.Ct = torch.tensor(self.cls, device=DEV)
        self.Pflat = self.Pt.reshape(env.n, -1)
        self.Psq = (self.Pflat ** 2).sum(1)
        self.cnt = torch.tensor(cn, device=DEV)


def patch_scores(env: DenseEnv, kind):
    if kind == "random":
        return np.random.default_rng(V1.SEED).random((env.n, 256))
    m = np.load(MAPS_NPZ, allow_pickle=True)
    order = {v: r for r, v in enumerate(m["view"])}
    return m[kind][[order[v] for v in env.S.view]]


# ================================================================ rollout evaluation
@torch.no_grad()
def nearest_patch(lat, Z):
    """Z: B x 256 x 384 -> (B x n) squared distances / token-dim (matches mean MSE)."""
    z = Z.reshape(len(Z), -1)
    d = (z ** 2).sum(1, keepdim=True) + lat.Psq[None] - 2 * z @ lat.Pflat.T
    return d / z.shape[1]


@torch.no_grad()
def eval_rollouts(env, lat, starts, train_tr, mp=None, mc=None, H=5, n_seq=5, seed=V1.SEED, baselines=True):
    """Random action sequences from each start; per-step metrics, on all actions and on real moves only."""
    rng = np.random.default_rng(seed)
    s0 = np.repeat(starts, n_seq)
    acts = rng.integers(0, N_A, (len(s0), H))
    true = np.zeros_like(acts)
    moved = np.zeros_like(acts, dtype=bool)
    s = s0.copy()
    for h in range(H):
        s2 = env.T[s, acts[:, h]]
        moved[:, h] = s2 != s
        s, true[:, h] = s2, s2
    s0t, at = torch.tensor(s0, device=DEV), torch.tensor(acts, device=DEV)
    rows = []

    def add(name, space, h, err, rank, cosv):
        for subset, m in (("all", np.ones(len(s0), bool)), ("moves", moved[:, h])):
            r = dict(model=name, space=space, step=h + 1, subset=subset, n=int(m.sum()),
                     top1=float((rank[m] == 0).mean()), top5=float((rank[m] < 5).mean()))
            if err is not None:
                r["mse"] = float(err[m].mean())
            if cosv is not None:
                r["cos"] = float(cosv[m].mean())
            rows.append(r)

    def patch_metrics(name, Zfun):
        for h in range(H):
            errs, ranks = [], []
            for b in range(0, len(s0), 256):
                Z = Zfun(h, b, b + 256)
                d = nearest_patch(lat, Z)
                tt = torch.tensor(true[b:b + 256, h], device=DEV)
                dt = d.gather(1, tt[:, None])
                ranks.append((d < dt).sum(1).cpu().numpy())
                errs.append(dt[:, 0].cpu().numpy())
            add(name, "patch", h, np.concatenate(errs), np.concatenate(ranks), None)

    def cls_metrics(name, Zc):                 # Zc: B x H x 384 raw-CLS space
        for h in range(H):
            z = torch.nn.functional.normalize(Zc[:, h], dim=-1)
            sim = z @ lat.cnt.T
            tt = torch.tensor(true[:, h], device=DEV)
            st = sim.gather(1, tt[:, None])
            add(name, "cls", h, None, (sim > st).sum(1).cpu().numpy(), st[:, 0].cpu().numpy())

    if baselines:
        patch_metrics("copy", lambda h, a, b: lat.Pt[s0t[a:b]])
        cls_metrics("copy", torch.tensor(lat.cls_raw[s0], device=DEV)[:, None].expand(-1, H, -1))
        cn = lat.cos
        cur = s0.copy()
        nn_states = np.zeros_like(acts)
        by_a = {a: train_tr[train_tr[:, 1] == a] for a in range(N_A)}
        for h in range(H):
            for a in range(N_A):
                m = acts[:, h] == a
                cand = by_a[a]
                j = np.argmax(cn[cur[m]][:, cand[:, 0]], 1)
                cur[m] = cand[j, 2]
            nn_states[:, h] = cur
        patch_metrics("nearest nbr", lambda h, a, b: lat.Pt[torch.tensor(nn_states[a:b, h], device=DEV)])
        cls_metrics("nearest nbr", torch.tensor(lat.cls_raw[nn_states], device=DEV))
    if mp is not None:                         # chunk-major: each chunk is rolled out once
        errs = {h: [] for h in range(H)}
        ranks = {h: [] for h in range(H)}
        for b in range(0, len(s0), 256):
            Z = V1.rollout_patch(mp, lat, s0t[b:b + 256], at[b:b + 256])
            for h in range(H):
                d = nearest_patch(lat, Z[:, h])
                tt = torch.tensor(true[b:b + 256, h], device=DEV)
                dt = d.gather(1, tt[:, None])
                ranks[h].append((d < dt).sum(1).cpu().numpy())
                errs[h].append(dt[:, 0].cpu().numpy())
        for h in range(H):
            add("patch WM", "patch", h, np.concatenate(errs[h]), np.concatenate(ranks[h]), None)
    if mc is not None:
        Zc = V1.rollout_cls(mc, lat, s0t, at)
        Zc = Zc * torch.tensor(lat.csd, device=DEV) + torch.tensor(lat.cmu, device=DEV)
        cls_metrics("CLS WM", Zc)
    return pd.DataFrame(rows)


# ================================================================ batched CEM-MPC
class Planner:
    """CEM over discrete action sequences, many episodes per GPU call. cost = min over the horizon of the
    distance from the imagined latent to the NEAREST goal-set latent (+ a tiny step penalty)."""

    def __init__(self, lat, kind, model, H=16, pop=128, iters=4, elites=16, ep_batch=16, gen=None):
        self.lat, self.kind, self.m, self.H = lat, kind, model, H
        self.pop, self.iters, self.elites, self.EB = pop, iters, elites, ep_batch
        self.gen = gen
        self.extra = None
        self.tie = 0.002 * torch.arange(1, H + 1, device=DEV)
        if kind == "cls":
            self.csd = torch.tensor(lat.csd, device=DEV)
            self.cmu = torch.tensor(lat.cmu, device=DEV)

    def _goal_tensors(self, gset):
        if self.kind == "vec":                 # LeWM-style latent: squared L2 to the nearest goal latent
            return self.lat.Ct[gset]
        if self.kind == "cls":
            g = self.lat.Ct[gset] * self.csd + self.cmu
            return torch.nn.functional.normalize(g, dim=-1)
        G = self.lat.Pflat[gset].half()
        return G, (G.float() ** 2).sum(1)

    @torch.no_grad()
    def _cost(self, s, acts, goal_of, gt):
        """s: (B,) start states, acts: (B, H), goal_of: (B,) goal index into gt list -> (B, H) distances."""
        B = len(s)
        out = torch.empty(B, self.H, device=DEV)
        if self.kind == "vec":
            z = V1.rollout_cls(self.m, self.lat, s, acts)                       # B x H x d
            self._zbefore = torch.cat([self.lat.Ct[s][:, None], z[:, :-1]], 1)  # latent seen before each action
            for gi, g in enumerate(gt):
                m = goal_of == gi
                if m.any():
                    zm = z[m]
                    d = torch.cdist(zm.reshape(-1, zm.shape[-1]), g) ** 2
                    out[m] = d.min(1).values.reshape(zm.shape[0], self.H) / zm.shape[-1]
            return out
        if self.kind == "cls":
            z = V1.rollout_cls(self.m, self.lat, s, acts) * self.csd + self.cmu
            z = torch.nn.functional.normalize(z, dim=-1)
            for gi, g in enumerate(gt):
                m = goal_of == gi
                if m.any():
                    out[m] = 1 - (z[m] @ g.T).max(-1).values
            return out
        half = next(self.m.parameters()).dtype == torch.float16
        cur = self.lat.Pt[s].half() if half else self.lat.Pt[s]
        idx = self.m.top[s] if self.m.top is not None else torch.arange(256, device=DEV).expand(B, -1)
        for h in range(self.H):
            with torch.autocast("cuda", torch.bfloat16, enabled=not half):
                cur = self.m(V1.select(cur, idx), idx, acts[:, h])
            zf = cur.reshape(B, -1)
            zsq = (zf.float() ** 2).sum(1)
            for gi, (G, gsq) in enumerate(gt):
                m = goal_of == gi
                if m.any():
                    d = zsq[m, None] + gsq[None] - 2 * (zf[m].half() @ G.T).float()
                    out[m, h] = d.min(1).values / zf.shape[1]
        return out

    @torch.no_grad()
    def first_actions(self, states, goal_idx, gt, return_cost=False):
        """Plan from each (state, goal) pair; returns the first action of the best sequence per episode
        (and the best sequence's cost and argmin step if return_cost)."""
        E = len(states)
        probs = torch.full((E, self.H, N_A), 1 / N_A, device=DEV)
        best_c = torch.full((E,), float("inf"), device=DEV)
        best_seq = torch.zeros(E, self.H, dtype=torch.long, device=DEV)
        best_t = torch.zeros(E, dtype=torch.long, device=DEV)
        st = torch.tensor(np.repeat(states, self.pop), device=DEV)
        go = torch.tensor(np.repeat(goal_idx, self.pop), device=DEV)
        for _ in range(self.iters):
            acts = torch.multinomial(probs.reshape(-1, N_A), self.pop, replacement=True, generator=self.gen)
            acts = acts.reshape(E, self.H, self.pop).permute(0, 2, 1).reshape(E * self.pop, self.H)
            d = self._cost(st, acts, go, gt) + self.tie
            c, t = d.min(1)
            if self.extra is not None:   # optional per-sequence action cost (human-likeness), same units as c
                c = c + self.extra(acts, go, getattr(self, "_zbefore", None))
            c, t = c.reshape(E, self.pop), t.reshape(E, self.pop)
            A = acts.reshape(E, self.pop, self.H)
            o = torch.argsort(c, 1)[:, :self.elites]
            top = c.gather(1, o[:, :1])[:, 0]
            imp = top < best_c
            best_c = torch.where(imp, top, best_c)
            bi = o[:, 0]
            best_seq[imp] = A[torch.arange(E, device=DEV), bi][imp]
            best_t[imp] = t[torch.arange(E, device=DEV), bi][imp]
            el = A.gather(1, o[..., None].expand(-1, -1, self.H))               # E x elites x H
            freq = torch.nn.functional.one_hot(el, N_A).float().mean(1)        # E x H x 6
            probs = (0.8 * freq + 0.2 * probs).clamp_min(0.01)
            probs = probs / probs.sum(-1, keepdim=True)
        a = best_seq[:, 0].cpu().numpy()
        if return_cost:
            return a, best_c.cpu().numpy(), (best_t + 1).cpu().numpy()
        return a

    def run(self, env, goals, episodes, max_steps=40, log=None):
        """episodes: list of (start, goal_name). Returns per-episode dicts with the full path."""
        names = list(goals.sets)
        gt = [self._goal_tensors(goals.sets[n]) for n in names]
        res = []
        for b in range(0, len(episodes), self.EB):
            chunk = episodes[b:b + self.EB]
            cur = np.array([s for s, _ in chunk])
            gidx = np.array([names.index(g) for _, g in chunk])
            paths = [[int(s)] for s in cur]
            done = np.array([goals.success[g][s] for s, g in chunk])
            steps = np.zeros(len(chunk), int)
            for t in range(max_steps):
                act = np.where(~done)[0]
                if not len(act):
                    break
                a = self.first_actions(cur[act], gidx[act], gt)
                for k, e in enumerate(act):
                    cur[e] = env.T[cur[e], a[k]]
                    paths[e].append(int(cur[e]))
                    steps[e] = t + 1
                    done[e] = goals.success[chunk[e][1]][cur[e]]
            for e, (s, g) in enumerate(chunk):
                res.append(dict(start=int(s), goal=g, success=bool(done[e]), steps=int(steps[e]) if done[e] else max_steps,
                                final=int(cur[e]), path=paths[e]))
            if log:
                log(f"    episodes {b + len(chunk)}/{len(episodes)}")
        return res


def random_walk(env, goals, episodes, rng, max_steps=40):
    out = []
    for s, g in episodes:
        cur, path, ok = s, [s], goals.success[g][s]
        t = 0
        while not ok and t < max_steps:
            cur = int(env.T[cur, rng.integers(N_A)])
            path.append(cur)
            t += 1
            ok = goals.success[g][cur]
        out.append(dict(start=int(s), goal=g, success=bool(ok), steps=t if ok else max_steps, final=cur, path=path))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def first_per_goal(eps, per=(("SA", 34), ("SB", 33), ("SC", 33))):
    """The first starts per goal of a planning list: 100 episodes, the same for every model (strict split)."""
    per, out, cnt = dict(per), [], {}
    for s, g in eps:
        if cnt.get(g, 0) < per.get(g, 0):
            cnt[g] = cnt.get(g, 0) + 1
            out.append((s, g))
    return out
