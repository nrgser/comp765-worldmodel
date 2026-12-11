"""v2: does the world model pick the right direction? (the signal the planner actually uses)

For each held-out view s (strict split: never seen; unseen region) and shelf g, not already at the goal:
  * imagined: for each of the 6 actions, the model predicts the next latent; the action whose prediction is
    closest to the goal set (latent distance) is 'chosen'. Correct if that action truly shortens the path
    (BFS moves to the success set drop by one).
  * real next view: the same choice using the real next view's latent, i.e. a perfect predictor; this
    isolates whether the encoder's space points the right way.
Chance = the share of actions that are shortest-path moves. Mean over 3 seeds, 95% CI by bootstrap over
(view, shelf) pairs. Writes action_signal.csv / .json."""
import importlib

import numpy as np
import pandas as pd
import torch

from wm2 import DenseEnv, Goals, Latents, N_A  # noqa: I001
from dense import OUT, SEEDS, save_json
import common as V1

LW = importlib.import_module("17_lewm")
T13 = importlib.import_module("13_train")
N_BOOT = 2000


def boot(x, rng):
    x = np.asarray(x, float)
    v = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


@torch.no_grad()
def dist_to_set(Zq, G, kind):
    if kind == "cls":
        zq = torch.nn.functional.normalize(Zq, dim=-1)
        return 1 - (zq @ torch.nn.functional.normalize(G, dim=-1).T).max(1).values
    zq = Zq.reshape(len(Zq), -1)
    g = G.reshape(len(G), -1)
    return ((zq ** 2).sum(1, keepdim=True) + (g ** 2).sum(1)[None] - 2 * zq @ g.T).min(1).values / zq.shape[1]


def main():
    env = DenseEnv()
    lat = Latents(env)
    goals = Goals(env, lat)
    ims = LW.load_images(env)
    rng = np.random.default_rng(0)
    csd, cmu = torch.tensor(lat.csd, device=V1.DEV), torch.tensor(lat.cmu, device=V1.DEV)
    rows = []
    for split, lab in (("interp_strict", "strict interpolation (never-seen views)"), ("extrap", "unseen region")):
        held = np.load(OUT / f"test_mask_{split}.npy")
        tr = np.load(OUT / f"trans_{split}_train.npy")
        pairs = [(s, g) for g in goals.sets for s in np.where(held)[0]
                 if np.isfinite(goals.dist[g][s]) and goals.dist[g][s] > 0]
        S = torch.tensor([s for s, _ in pairs], device=V1.DEV)
        good = np.array([[goals.dist[g][env.T[s, a]] == goals.dist[g][s] - 1 for a in range(N_A)] for s, g in pairs])
        chance = good.mean(1)
        rows.append(dict(split=lab, model="chance (random action)", how="—", acc=float(chance.mean()), lo=np.nan, hi=np.nan, sd=np.nan))
        res = {}
        for seed in SEEDS:
            mp = T13.load_or_train_patch(lat, tr, split, seed)
            mp.eval()
            mc = T13.load_or_train_cls(lat, tr, split, seed)
            ck = torch.load(OUT / f"lewm_{split}_s{seed}.pt")
            enc, pred = LW.Encoder().to(V1.DEV), LW.Predictor().to(V1.DEV)
            enc.load_state_dict(ck["enc"])
            pred.load_state_dict(ck["pred"])
            enc.eval()
            pred.eval()
            Zj = LW.encode_all(enc, ims)
            spaces = {"DINOv2 patch": ("patch", lat.Pt), "DINOv2 CLS": ("cls", torch.tensor(lat.cls_raw, device=V1.DEV)),
                      "JEPA": ("vec", Zj)}
            with torch.no_grad():
                for name, (kind, Z) in spaces.items():
                    dimg, dreal = np.zeros((len(pairs), N_A)), np.zeros((len(pairs), N_A))
                    for g in goals.sets:
                        idx = np.array([i for i, (_, gg) in enumerate(pairs) if gg == g])
                        G = Z[goals.sets[g]]
                        for a in range(N_A):
                            s_ = S[idx]
                            nxt = torch.tensor(env.T[s_.cpu().numpy(), a], device=V1.DEV)
                            dreal[idx, a] = dist_to_set(Z[nxt], G, kind).cpu().numpy()
                            act = torch.full((len(idx),), a, device=V1.DEV)
                            if name == "DINOv2 patch":
                                zp = torch.cat([V1.rollout_patch(mp, lat, s_[b:b + 128], act[b:b + 128, None])[:, 0]
                                                for b in range(0, len(idx), 128)])
                            elif name == "DINOv2 CLS":
                                zp = mc(lat.Ct[s_], act) * csd + cmu
                            else:
                                zp = pred(Zj[s_], act)
                            dimg[idx, a] = dist_to_set(zp, G, kind).cpu().numpy()
                    for how, d in (("imagined (model's prediction)", dimg), ("real next view (perfect predictor)", dreal)):
                        hit = good[np.arange(len(pairs)), d.argmin(1)].astype(float)
                        res.setdefault((name, how), []).append(hit)
            del mp, mc, enc, pred
            torch.cuda.empty_cache()
        for (name, how), hits in res.items():
            m = np.mean(hits, 0)
            lo, hi = boot(m, rng)
            rows.append(dict(split=lab, model=name, how=how, acc=float(m.mean()), lo=lo, hi=hi,
                             sd=float(np.std([h.mean() for h in hits], ddof=1)), n=len(pairs)))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "action_signal.csv", index=False)
    save_json(T.to_dict("records"), OUT / "action_signal.json")
    print(T.round(3).to_string())


if __name__ == "__main__":
    main()
