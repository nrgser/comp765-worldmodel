"""
COMP 765: DINO-WM-style latent world model on the SA / SB / SC NeRF pilot aisle.

Shared pieces: paths, the grid environment over valid NeRF views, the latent store, the
predictor, rollouts and the CEM-MPC planner. All data comes from a single store (not included).
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from worldmodel import config as C  # noqa: E402  (also puts scripts/ on sys.path)

OUT = C.WM_DIR / "comp765"
FIG = C.FIGURES
REPORT = HERE / "comp765_wm.md"
OUT.mkdir(parents=True, exist_ok=True)
SEED = C.SEED
DEV = "cuda" if torch.cuda.is_available() else "cpu"

ACTIONS = ("forward", "back", "left", "right", "turn+45", "turn-45")
A_SHORT = ("F", "B", "L", "R", "+", "-")
N_A = len(ACTIONS)
GOAL_COS = 0.9
DG_DIR = C.sp.OUTPUTS / "salience" / C.SAL_AREA / "salience"     # {view}_dg.npz (DeepGaze IIE, logd 120x160)
REL_CH = {"query_a": 0, "query_b": 1, "query_c": 2}              # order of salience_pipeline.QUERIES
GOAL_SPEC = {   # shelf -> (face key in hmm_shelf_pipeline.TARGETS, facing yaw, LERF category (user-given, unverified))
    "SA": (None, 180.0, "query_a"),
    "SB": (None, 0.0, "query_b"),
    "SC": (None, 0.0, "query_b"),
}


def cell_key(x, y):
    return int(np.floor(x / C.GRID_M)), int(np.floor(y / C.GRID_M))


# ================================================================ environment
class Env:
    """States = valid primary NeRF views (cell, yaw). A move whose target view is not a state is
    blocked: the agent stays where it is (s' = s), like bumping into a shelf."""

    def __init__(self):
        ix = pd.read_csv(C.index_path())
        ix["row"] = np.arange(len(ix))
        S = ix[ix.is_primary & ix.is_valid].reset_index(drop=True)
        S["yaw"] = S.yaw.round().astype(int) % 360
        S["ci"], S["cj"] = zip(*[cell_key(x, y) for x, y in zip(S.x, S.y)])
        self.S = S
        self.n = len(S)
        self.lookup = {(ci, cj, yw): i for i, (ci, cj, yw) in enumerate(zip(S.ci, S.cj, S.yaw))}
        self.cells = sorted(set(zip(S.ci, S.cj)))
        self.T = np.array([[self._step(i, a) for a in range(N_A)] for i in range(self.n)])   # n x 6 next state
        self.valid = self.T != np.arange(self.n)[:, None]
        self.D = self._all_pairs()

    def _step(self, i, a):
        r = self.S.iloc[i]
        yw = int(r.yaw)
        if a >= 4:
            key = (r.ci, r.cj, (yw + (45 if a == 4 else -45)) % 360)
        else:
            ang = np.radians(yw + {0: 0, 1: 180, 2: 90, 3: -90}[a])
            key = (r.ci + int(round(np.cos(ang))), r.cj + int(round(np.sin(ang))), yw)
        return self.lookup.get(key, i)

    def _all_pairs(self):
        D = np.full((self.n, self.n), -1, int)
        for s in range(self.n):
            D[s, s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v in self.T[u]:
                    if D[s, v] < 0:
                        D[s, v] = D[s, u] + 1
                        q.append(v)
        return D

    def oracle_path(self, s, g):
        """Shortest action sequence s -> g (list of states), or None."""
        if self.D[s, g] < 0:
            return None
        path = [s]
        while path[-1] != g:
            u = path[-1]
            path.append(next(v for v in self.T[u] if self.D[v, g] == self.D[u, g] - 1))
        return path

    def xy(self, i):
        r = self.S.iloc[i]
        return float(r.x), float(r.y)

    def name(self, i):
        return self.S.view.iloc[i]


# ================================================================ latents
class Latents:
    def __init__(self, env: Env):
        f = np.load(C.features_path())
        rows = env.S.row.values
        P = f["patches"][rows].astype(np.float32)          # n x 256 x 384
        self.mu, self.sd = P.reshape(-1, 384).mean(0), P.reshape(-1, 384).std(0) + 1e-6
        self.P = (P - self.mu) / self.sd                    # standardised per channel
        cls = f["cls"][rows].astype(np.float32)
        self.cls_raw = cls
        self.cmu, self.csd = cls.mean(0), cls.std(0) + 1e-6
        self.cls = (cls - self.cmu) / self.csd
        cn = cls / np.linalg.norm(cls, axis=1, keepdims=True)
        self.cos = cn @ cn.T                                # real CLS cosine between states (success test)
        self.Pt = torch.tensor(self.P, device=DEV)
        self.Ct = torch.tensor(self.cls, device=DEV)


# ================================================================ attention maps -> 16x16 patch scores
def _pool16(m):
    t = torch.tensor(np.asarray(m, np.float32))[None, None]
    return torch.nn.functional.adaptive_avg_pool2d(t, (16, 16))[0, 0].numpy().ravel()


def patch_scores(env: Env, kind: str):
    """n x 256 score per patch. kind: deepgaze | lerf_query_a | lerf_query_b | random.
    DINOv2 saw the 640x480 render squashed to 224x224, so a 16x16 area pool lines up with the patches."""
    if kind == "random":
        return np.random.default_rng(SEED).random((env.n, 256))
    cache = OUT / f"scores_{kind}.npy"
    if cache.exists():
        return np.load(cache)
    out = []
    for v in env.S.view:
        if kind == "deepgaze":
            out.append(_pool16(np.exp(np.load(DG_DIR / f"{v}_dg.npz")["logd"].astype(np.float32))))
        else:
            rel = np.load(C.RENDER_DIR / f"{v}_rel.npz")["rel"][REL_CH[kind.split("_", 1)[1]]]
            out.append(_pool16(rel.astype(np.float32) / 255))
    out = np.array(out)
    np.save(cache, out)
    return out


# ================================================================ predictor
class Predictor(nn.Module):
    """DINO-WM-style: frozen DINOv2 patch tokens (a selected subset, with their positions) + an
    action token + 256 query tokens -> transformer -> the next view's 256 patch tokens."""

    def __init__(self, d=192, layers=4, heads=4, dim=384, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(dim, d)
        self.pos = nn.Parameter(torch.randn(256, d) * 0.02)
        self.qpos = nn.Parameter(torch.randn(256, d) * 0.02)
        self.act = nn.Embedding(N_A, d)
        L = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(L, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim))

    def forward(self, tok, pos_idx, a):
        x = self.inp(tok) + self.pos[pos_idx]                          # B x k x d
        q = self.qpos.unsqueeze(0).expand(len(tok), -1, -1)            # B x 256 x d
        h = self.tf(torch.cat([x, self.act(a)[:, None], q], 1))
        return self.out(h[:, -256:])


class ClsMLP(nn.Module):
    def __init__(self, dim=384, h=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + N_A, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, c, a):
        return c + self.net(torch.cat([c, nn.functional.one_hot(a, N_A).float()], 1))


def select(tok, scores_idx):
    """tok B x 256 x D, scores_idx B x k (patch indices) -> B x k x D."""
    return torch.gather(tok, 1, scores_idx[..., None].expand(-1, -1, tok.shape[-1]))


def train_patch(lat: Latents, trans, k=256, scores=None, steps=4000, bs=64, lr=3e-4, seed=SEED, log=None):
    """trans: array (m, 3) of (s, a, s'). scores: n x 256 patch ranking (None -> all 256)."""
    torch.manual_seed(seed)
    m = Predictor().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    top = topk_idx(scores, k) if k < 256 else None
    tr = torch.tensor(trans, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    m.train()
    for it in range(steps):
        b = tr[torch.randint(len(tr), (bs,), generator=g).to(DEV)]
        s, a, s2 = b[:, 0], b[:, 1], b[:, 2]
        idx = top[s] if top is not None else torch.arange(256, device=DEV).expand(len(s), -1)
        with torch.autocast("cuda", torch.bfloat16):
            pred = m(select(lat.Pt[s], idx), idx, a)
        loss = ((pred.float() - lat.Pt[s2]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (it % 1000 == 0 or it == steps - 1):
            log(f"  k={k} step {it} loss {loss.item():.4f}")
    m.eval()
    m.top = top
    return m


def train_cls(lat: Latents, trans, steps=4000, bs=64, lr=1e-3, seed=SEED):
    torch.manual_seed(seed)
    m = ClsMLP().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    tr = torch.tensor(trans, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        b = tr[torch.randint(len(tr), (bs,), generator=g).to(DEV)]
        loss = ((m(lat.Ct[b[:, 0]], b[:, 1]) - lat.Ct[b[:, 2]]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    return m


def topk_idx(scores, k):
    return torch.tensor(np.argsort(-scores, 1)[:, :k].copy(), device=DEV)


# ================================================================ rollouts (no teacher forcing)
@torch.no_grad()
def rollout_patch(m, lat, s0, acts):
    """s0: (B,) start states; acts: (B, H) -> B x H x 256 x 384 predicted latents.
    For top-k models the patch positions are chosen on the real start view and kept for the rollout."""
    B, H = acts.shape
    half = next(m.parameters()).dtype == torch.float16           # planning: fp16 weights, inference fast path
    cur = lat.Pt[s0].half() if half else lat.Pt[s0]
    idx = m.top[s0] if m.top is not None else torch.arange(256, device=DEV).expand(B, -1)
    outs = []
    for h in range(H):
        with torch.autocast("cuda", torch.bfloat16, enabled=not half):
            cur = m(select(cur, idx), idx, acts[:, h])
        cur = cur if half else cur.float()
        outs.append(cur)
    return torch.stack(outs, 1).float()


@torch.no_grad()
def rollout_cls(m, lat, s0, acts):
    cur, outs = lat.Ct[s0], []
    for h in range(acts.shape[1]):
        cur = m(cur, acts[:, h])
        outs.append(cur)
    return torch.stack(outs, 1)


# ================================================================ CEM-MPC
@torch.no_grad()
def cem_plan(cost_fn, s, H=8, pop=128, iters=4, elites=16, rng=None):
    """Categorical CEM over discrete action sequences. cost_fn(s, acts (pop,H)) -> (pop,) cost.
    Returns the first action of the best sequence found."""
    probs = torch.full((H, N_A), 1 / N_A, device=DEV)
    best, best_c = None, np.inf
    for _ in range(iters):
        acts = torch.multinomial(probs, pop, replacement=True, generator=rng).T   # pop x H
        c = cost_fn(s, acts)
        o = torch.argsort(c)[:elites]
        if c[o[0]].item() < best_c:
            best_c, best = c[o[0]].item(), acts[o[0]].clone()
        freq = nn.functional.one_hot(acts[o], N_A).float().mean(0)
        probs = 0.8 * freq + 0.2 * probs
        probs = probs.clamp_min(0.01)
        probs = probs / probs.sum(1, keepdim=True)
    return int(best[0])


def step_weight(H):
    return 0.002 * torch.arange(1, H + 1, device=DEV)    # tiny tie-break toward reaching the goal sooner


def patch_cost(m, lat, goal):
    gP = lat.Pt[goal]

    def f(s, acts):
        z = rollout_patch(m, lat, torch.full((len(acts),), s, device=DEV), acts)
        d = ((z - gP) ** 2).mean((2, 3))                  # pop x H
        return (d + step_weight(acts.shape[1])).min(1).values
    return f


def cls_cost(m, lat, goal):
    g = lat.Ct[goal]

    def f(s, acts):
        z = rollout_cls(m, lat, torch.full((len(acts),), s, device=DEV), acts)
        z = z * torch.tensor(lat.csd, device=DEV) + torch.tensor(lat.cmu, device=DEV)
        gr = g * torch.tensor(lat.csd, device=DEV) + torch.tensor(lat.cmu, device=DEV)
        d = 1 - torch.nn.functional.cosine_similarity(z, gr[None, None], dim=-1)
        return (d + step_weight(acts.shape[1])).min(1).values
    return f


def is_success(env, lat, s, goal):
    return s == goal or lat.cos[s, goal] >= GOAL_COS


def run_episode(env, lat, s, goal, policy, max_steps=30):
    """policy(s) -> action. Returns (success, steps, path)."""
    path = [s]
    if is_success(env, lat, s, goal):
        return True, 0, path
    for t in range(1, max_steps + 1):
        s = int(env.T[s, policy(s)])
        path.append(s)
        if is_success(env, lat, s, goal):
            return True, t, path
    return False, max_steps, path


def load_env_meta():
    return json.loads((OUT / "env.json").read_text())


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# ================================================================ figure colours (dataviz reference palette, fixed per method)
MCOL = {"patch WM": "#2a78d6", "CLS WM": "#eb6834", "copy": "#1baf7a", "nearest nbr": "#eda100",
        "random walk": "#e87ba4", "oracle": "#008300"}
RCOL = {"deepgaze": "#2a78d6", "lerf": "#eb6834", "random": "#1baf7a"}
