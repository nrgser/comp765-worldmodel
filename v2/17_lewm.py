"""v2 step 6: a LeWM-style end-to-end JEPA world model (Maes, Le Lidec, Scieur, LeCun, Balestriero,
arXiv 2603.19312) vs the frozen DINO-WM version, same splits, seeds and evaluation.

Following the paper:
  * encoder ViT-Tiny (patch 14, 12 layers, 3 heads, dim 192) at 224x224, CLS token -> projector
    (Linear + BatchNorm1d), trained from scratch
  * predictor: 6-layer transformer, 16 heads, dropout 0.1, action conditioning by AdaLN-zero, output
    projector (Linear + BatchNorm1d); history length 1 (as the paper's TwoRoom setting: our states are
    fully observed)
  * loss = MSE(pred(z_t, a_t), z_{t+1}) + 0.1 * SIGReg(Z), no stop-gradient, no EMA, batch 128
  * SIGReg: M = 1024 random unit projections per step, Epps-Pulley statistic against N(0, 1) with weight
    w(t) = exp(-t^2 / 2), trapezoid on 17 nodes in [0.2, 4]
Our choices (not given in what we read of the paper): AdamW lr 3e-4, weight decay 0.05, cosine schedule
with 300 warm-up steps, 6,000 steps, mild brightness/contrast jitter, the Epps-Pulley statistic scaled by
the batch size N (as in the LeJEPA reference code), SIGReg applied to the encoder embeddings of z_t and
z_{t+1}. Planning reuses our CEM-MPC (horizon 16, min-over-horizon cost to the nearest goal-set latent,
squared L2) so it is compared with DINO-WM on equal terms, not the paper's terminal-cost continuous CEM."""
import importlib
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from timm.models.vision_transformer import VisionTransformer

from wm2 import DenseEnv, Goals, Latents, N_A, Planner  # noqa: I001
from dense import OUT, RENDER_DIR, SEEDS, save_json
import common as V1

P14 = importlib.import_module("14_plan")
DEV = V1.DEV
from dense import FAST  # noqa: E402
D_EMB, STEPS, BS, LR, WD, WARM, LAMBDA, M_SLICES = 192, (50 if FAST else 6000), (32 if FAST else 128), 3e-4, 0.05, 300, 0.1, 1024
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


class Projector(nn.Module):
    def __init__(self, d=D_EMB):
        super().__init__()
        self.lin, self.bn = nn.Linear(d, d), nn.BatchNorm1d(d)

    def forward(self, x):
        return self.bn(self.lin(x))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = VisionTransformer(img_size=224, patch_size=14, embed_dim=D_EMB, depth=12, num_heads=3,
                                     num_classes=0, global_pool="token")
        self.proj = Projector()

    def forward(self, x):
        return self.proj(self.vit(x))


class AdaLNBlock(nn.Module):
    """Pre-norm transformer block with AdaLN-zero action conditioning (DiT style)."""

    def __init__(self, d=D_EMB, heads=16, drop=0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        h = self.n2(x) * (1 + s2) + b2
        return x + g2 * self.mlp(h)


class Predictor(nn.Module):
    def __init__(self, d=D_EMB, layers=6):
        super().__init__()
        self.act = nn.Embedding(N_A, d)
        self.pos = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([AdaLNBlock(d) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.proj = Projector(d)

    def forward(self, z, a):
        x = z[:, None] + self.pos
        c = self.act(a)
        for b in self.blocks:
            x = b(x, c)
        return self.proj(self.norm(x[:, 0]))


def sigreg(Z, m=M_SLICES):
    """Epps-Pulley statistic of M random 1-D projections of Z (N x d) against N(0, 1), averaged over slices."""
    N = Z.shape[0]
    u = F.normalize(torch.randn(Z.shape[1], m, device=Z.device), dim=0)
    h = Z.float() @ u                                            # N x M
    t = torch.linspace(0.2, 4.0, 17, device=Z.device)
    ht = h[..., None] * t                                        # N x M x T
    re, im = torch.cos(ht).mean(0), torch.sin(ht).mean(0)       # M x T
    phi0 = torch.exp(-0.5 * t ** 2)
    err = ((re - phi0) ** 2 + im ** 2) * torch.exp(-0.5 * t ** 2)
    return (torch.trapezoid(err, t, dim=-1) * N).mean()


def load_images(env):
    ims = np.stack([np.asarray(Image.open(RENDER_DIR / f"{v}.png").convert("RGB")) for v in env.S.view])
    return torch.tensor(ims, device=DEV).permute(0, 3, 1, 2).contiguous()    # uint8 N x 3 x 224 x 224


def prep(x, aug=False, gen=None):
    x = x.float() / 255
    if aug:
        b = 1 + 0.1 * (torch.rand(len(x), 1, 1, 1, device=DEV, generator=gen) * 2 - 1)
        c = 1 + 0.1 * (torch.rand(len(x), 1, 1, 1, device=DEV, generator=gen) * 2 - 1)
        m = x.mean((1, 2, 3), keepdim=True)
        x = ((x - m) * c + m) * b
        x = x.clamp(0, 1)
    return (x - MEAN) / STD


def train(ims, tr, seed, log):
    torch.manual_seed(seed)
    enc, pred = Encoder().to(DEV), Predictor().to(DEV)
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / STEPS))))
    trt = torch.tensor(tr, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    hist = []
    for it in range(STEPS):
        b = trt[torch.randint(len(trt), (BS,), device=DEV, generator=gen)]
        x = prep(torch.cat([ims[b[:, 0]], ims[b[:, 2]]]), aug=True, gen=gen)
        with torch.autocast("cuda", torch.bfloat16):
            z = enc(x).float()
            zt, zt1 = z[:BS], z[BS:]
            p = pred(zt, b[:, 1]).float()
        lp = F.mse_loss(p, zt1)
        ls = sigreg(z)
        loss = lp + LAMBDA * ls
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == STEPS - 1:
            hist.append(dict(step=it, pred=lp.item(), sigreg=ls.item(), z_std=z.std(0).mean().item()))
            log(f"  step {it} pred {lp.item():.4f} sigreg {ls.item():.3f} z_std {z.std(0).mean().item():.3f}")
    return enc.eval(), pred.eval(), hist


@torch.no_grad()
def encode_all(enc, ims):
    return torch.cat([enc(prep(ims[i:i + 128])).float() for i in range(0, len(ims), 128)])


class LatAdapter:
    """What common.rollout_cls and wm2.Planner(kind='vec') need: Ct = the state latents."""

    def __init__(self, Z):
        self.Ct = Z


@torch.no_grad()
def eval_rollouts_vec(env, Z, pred, starts, tr, H=5, n_seq=5, seed=V1.SEED):
    """Same protocol as wm2.eval_rollouts, in the LeWM latent space (squared L2 / dim; also relative to
    the mean distance between two random states, comparable across latent spaces)."""
    rng = np.random.default_rng(seed)
    s0 = np.repeat(starts, n_seq)
    acts = rng.integers(0, N_A, (len(s0), H))
    true = np.zeros_like(acts)
    moved = np.zeros_like(acts, dtype=bool)
    s = s0.copy()
    for h in range(H):
        s2 = env.T[s, acts[:, h]]
        moved[:, h], true[:, h], s = s2 != s, s2, s2
    i, j = rng.integers(0, env.n, 4000), rng.integers(0, env.n, 4000)
    rand_pair = float(((Z[i] - Z[j]) ** 2).mean())
    rows = []

    def add(name, h, zh):
        d = torch.cdist(zh, Z) ** 2 / Z.shape[1]
        tt = torch.tensor(true[:, h], device=DEV)
        dt = d.gather(1, tt[:, None])[:, 0]
        rank = (d < dt[:, None]).sum(1).cpu().numpy()
        err = dt.cpu().numpy()
        for subset, m in (("all", np.ones(len(s0), bool)), ("moves", moved[:, h])):
            rows.append(dict(model=name, space="lewm", step=h + 1, subset=subset, n=int(m.sum()), mse=float(err[m].mean()),
                             rel_err=float(err[m].mean() / rand_pair), top1=float((rank[m] == 0).mean()),
                             top5=float((rank[m] < 5).mean())))

    cur = Z[torch.tensor(s0, device=DEV)]
    at = torch.tensor(acts, device=DEV)
    for h in range(H):
        add("copy", h, Z[torch.tensor(s0, device=DEV)])
        cur = pred(cur, at[:, h])
        add("LeWM", h, cur)
    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="interp,extrap")
    ap.add_argument("--subset", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    ims = load_images(env)
    roll_csv, plan_csv = OUT / "lewm_rollout.csv", OUT / "lewm_planning.csv"
    R = [pd.read_csv(roll_csv)] if roll_csv.exists() else []
    P = [pd.read_csv(plan_csv)] if plan_csv.exists() else []
    have = set(zip(P[0].split, P[0].seed)) if P else set()
    hist_all = {}
    for split in args.splits.split(","):
        tr = np.load(OUT / f"trans_{split}_train.npy")
        te = np.load(OUT / f"trans_{split}_test.npy")
        tm = np.load(OUT / f"test_mask_{split}.npy")
        eps = P14.episodes_for(env, goals, split, P14.N_PER_GOAL)
        if args.subset:
            from wm2 import first_per_goal
            eps = first_per_goal(eps)
        for seed in (SEEDS[:1] if FAST else SEEDS):
            if (split, seed) in have:
                continue
            log = lambda s: print(f"[lewm {split} s{seed}] {s}", flush=True)  # noqa: E731
            enc, pred, hist = train(ims, tr, seed, log)
            hist_all[f"{split}_s{seed}"] = hist
            torch.save(dict(enc=enc.state_dict(), pred=pred.state_dict()), OUT / f"lewm_{split}_s{seed}.pt")
            Z = encode_all(enc, ims)
            for which, st in (("test", np.unique(te[:, 0])), ("train", np.unique(tr[:, 0])[:400])):
                R.append(eval_rollouts_vec(env, Z, pred, st, tr).assign(split=split, seed=seed, starts=which))
            la = LatAdapter(Z)
            pl = Planner(la, "vec", pred, H=16, ep_batch=64, gen=torch.Generator(device=DEV).manual_seed(seed))
            res = pl.run(env, goals, eps, P14.MAX_STEPS)
            P.append(pd.DataFrame(P14.annotate(env, goals, lat, res, tm)).assign(split=split, seed=seed, model="LeWM"))
            pd.concat(R).to_csv(roll_csv, index=False)
            pd.concat(P).to_csv(plan_csv, index=False)
            print(f"[lewm {split} s{seed}] plan success {np.mean([r['success'] for r in res]):.3f}  "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            del enc, pred, pl
            torch.cuda.empty_cache()
    if hist_all:
        save_json(hist_all, OUT / "lewm_train_history.json")
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
