"""Fine-tuned DINOv2 control: does training the encoder on the aisle give JEPA its planning edge?

The LeWM recipe of 17_lewm.py with only the encoder changed:
  * dino_ft:     DINOv2 ViT-S/14 initialised from the pretrained weights and fine-tuned end to end
                 (encoder lr 1e-5, projector + predictor lr 3e-4)
  * dino_frozen: the same DINOv2 frozen; only the projector + predictor train (the JEPA head on frozen features)
Both: CLS (384) -> projector (Linear + BatchNorm) -> 192-d latent, the 6-block AdaLN predictor, loss =
next-latent MSE + 0.1 * SIGReg, 6,000 steps, batch 128, same augmentation, 3 seeds; strict split (planning on
the same first-100 starts per seed as the others) and unseen region (300 per seed). Evaluated exactly as the
JEPA: next-view accuracy in its own latent space and CEM planning (same planner settings).
Writes finetune_rollout.csv, finetune_planning.csv.   python 31_finetune_dino.py [--variants dino_ft,dino_frozen]"""
import argparse
import importlib
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from wm2 import DenseEnv, Goals, Latents, Planner, first_per_goal  # noqa: I001
from dense import C, OUT, SEEDS
import common as V1

LW = importlib.import_module("17_lewm")
P14 = importlib.import_module("14_plan")
DEV = V1.DEV
STEPS, BS, LR_HEAD, LR_ENC, WD, WARM, LAMBDA = 6000, 128, 3e-4, 1e-5, 0.05, 300, 0.1
NAME = {"dino_ft": "DINOv2 fine-tuned", "dino_frozen": "DINOv2 frozen + JEPA head"}


class DinoEncoder(nn.Module):
    def __init__(self, freeze):
        super().__init__()
        self.vit = torch.hub.load(C.DINO_REPO, C.DINO_MODEL)          # pretrained ViT-S/14, CLS output 384
        self.freeze = freeze
        if freeze:
            for p in self.vit.parameters():
                p.requires_grad_(False)
        self.proj = nn.Sequential(nn.Linear(384, LW.D_EMB), nn.BatchNorm1d(LW.D_EMB))

    def forward(self, x):
        if self.freeze:
            with torch.no_grad():
                h = self.vit(x)
        else:
            h = self.vit(x)
        return self.proj(h.float())


def train(ims, tr, seed, freeze, log):
    torch.manual_seed(seed)
    enc, pred = DinoEncoder(freeze).to(DEV), LW.Predictor().to(DEV)
    head = list(enc.proj.parameters()) + list(pred.parameters())
    groups = [{"params": head, "lr": LR_HEAD}]
    if not freeze:
        groups.append({"params": list(enc.vit.parameters()), "lr": LR_ENC})
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / STEPS))))
    if freeze:
        enc.vit.eval()
    trt = torch.tensor(tr, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    params = [p for g in groups for p in g["params"]]
    t0 = time.time()
    for it in range(STEPS):
        b = trt[torch.randint(len(trt), (BS,), device=DEV, generator=gen)]
        x = LW.prep(torch.cat([ims[b[:, 0]], ims[b[:, 2]]]), aug=True, gen=gen)
        with torch.autocast("cuda", torch.bfloat16):
            z = enc(x).float()
            p = pred(z[:BS], b[:, 1]).float()
        lp = F.mse_loss(p, z[BS:])
        ls = LW.sigreg(z)
        loss = lp + LAMBDA * ls
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == STEPS - 1:
            log(f"  step {it} pred {lp.item():.4f} sigreg {ls.item():.3f} z_std {z.std(0).mean().item():.3f} ({time.time() - t0:.0f}s)")
    return enc.eval(), pred.eval()


def main():
    global STEPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="dino_frozen,dino_ft")
    ap.add_argument("--splits", default="interp_strict,extrap")
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    STEPS = a.steps
    t0 = time.time()
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    ims = LW.load_images(env)
    rcsv, pcsv = OUT / "finetune_rollout.csv", OUT / "finetune_planning.csv"
    R = [pd.read_csv(rcsv)] if rcsv.exists() else []
    P = [pd.read_csv(pcsv)] if pcsv.exists() else []
    have = set(zip(P[0].variant, P[0].split, P[0].seed)) if P else set()
    for variant in a.variants.split(","):
        for split in a.splits.split(","):
            tr = np.load(OUT / f"trans_{split}_train.npy")
            te = np.load(OUT / f"trans_{split}_test.npy")
            tm = np.load(OUT / f"test_mask_{split}.npy")
            eps = P14.episodes_for(env, goals, split, P14.N_PER_GOAL)
            if split == "interp_strict":
                eps = first_per_goal(eps)
            for seed in SEEDS:
                if (variant, split, seed) in have:
                    continue
                log = lambda s: print(f"[{variant} {split} s{seed}] {s}", flush=True)  # noqa: E731
                enc, pred = train(ims, tr, seed, variant == "dino_frozen", log)
                torch.save(dict(proj=enc.proj.state_dict(), pred=pred.state_dict(),
                                vit=None if variant == "dino_frozen" else enc.vit.state_dict()), OUT / f"{variant}_{split}_s{seed}.pt")
                Z = LW.encode_all(enc, ims)
                for which, st in (("test", np.unique(te[:, 0])), ("train", np.unique(tr[:, 0])[:400])):
                    R.append(LW.eval_rollouts_vec(env, Z, pred, st, tr).replace({"model": {"LeWM": NAME[variant]}})
                             .assign(split=split, seed=seed, starts=which, variant=variant))
                pl = Planner(LW.LatAdapter(Z), "vec", pred, H=16, ep_batch=64, gen=torch.Generator(device=DEV).manual_seed(seed))
                res = pl.run(env, goals, eps, P14.MAX_STEPS)
                P.append(pd.DataFrame(P14.annotate(env, goals, lat, res, tm)).assign(split=split, seed=seed, model=NAME[variant], variant=variant))
                pd.concat(R).to_csv(rcsv, index=False)
                pd.concat(P).to_csv(pcsv, index=False)
                r1 = R[-2]
                acc = r1[(r1.subset == "moves") & (r1.step == 1) & (r1.model == NAME[variant])].top1.iloc[0]
                log(f"next-view acc (moves, 1 step) {acc:.3f}  plan success {np.mean([r['success'] for r in res]):.3f}  "
                    f"{(time.time() - t0) / 60:.1f} min")
                del enc, pred, pl
                torch.cuda.empty_cache()
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
