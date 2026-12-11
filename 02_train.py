"""Step 2: train the patch world model (k=256) and the CLS MLP; 1-5 step rollouts on test cells
vs copy-current and nearest-neighbour baselines."""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import (C, DEV, FIG, MCOL, N_A, OUT, SEED, Env, Latents, rollout_cls, rollout_patch,  # noqa: E402
                    train_cls, train_patch)

H, N_SEQ = 5, 20


def eval_rollouts(env, lat, starts, mp=None, mc=None, tr=None, H=H, n_seq=N_SEQ, seed=SEED):
    """Random action sequences from each start; returns long table of per-step metrics."""
    rng = np.random.default_rng(seed)
    s0 = np.repeat(starts, n_seq)
    acts = rng.integers(0, N_A, (len(s0), H))
    true = np.zeros_like(acts)
    s = s0.copy()
    for h in range(H):
        s = env.T[s, acts[:, h]]
        true[:, h] = s
    Pt, cls = lat.Pt, lat.cls_raw
    cn = torch.tensor(cls / np.linalg.norm(cls, axis=1, keepdims=True), device=DEV)
    rows = []
    s0t, at = torch.tensor(s0, device=DEV), torch.tensor(acts, device=DEV)

    def patch_metrics(name, Z):          # Z: B x H x 256 x 384 (standardised)
        for h in range(H):
            tgt = Pt[true[:, h]]
            mse = ((Z[:, h] - tgt) ** 2).mean((1, 2)).cpu().numpy()
            # retrieval: nearest real state by patch MSE (chunks to save memory)
            d = torch.stack([((Z[:, h] - Pt[j]) ** 2).mean((1, 2)) for j in range(env.n)], 1)
            top1 = (d.argmin(1).cpu().numpy() == true[:, h])
            rows.append(dict(model=name, space="patch", step=h + 1, mse=mse.mean(), top1=top1.mean(), n=len(mse)))

    def cls_metrics(name, Zc):           # Zc: B x H x 384 raw CLS space
        for h in range(H):
            z = torch.nn.functional.normalize(Zc[:, h], dim=-1)
            cos_true = (z * cn[true[:, h]]).sum(1).cpu().numpy()
            top1 = ((z @ cn.T).argmax(1).cpu().numpy() == true[:, h])
            rows.append(dict(model=name, space="cls", step=h + 1, cos=cos_true.mean(), top1=top1.mean(), n=len(z)))

    # copy-current
    patch_metrics("copy", Pt[s0t][:, None].expand(-1, H, -1, -1))
    cls_metrics("copy", torch.tensor(cls[s0], device=DEV)[:, None].expand(-1, H, -1))
    # nearest neighbour: train transition with the same action whose start CLS is nearest to the current state
    if tr is not None:
        cur = s0.copy()
        nn_states = np.zeros_like(acts)
        cnn = cn.cpu().numpy()
        for h in range(H):
            for i in range(len(cur)):
                cand = tr[tr[:, 1] == acts[i, h]]
                j = np.argmax(cnn[cand[:, 0]] @ cnn[cur[i]])
                cur[i] = cand[j, 2]
            nn_states[:, h] = cur
        patch_metrics("nearest nbr", Pt[torch.tensor(nn_states, device=DEV)])
        cls_metrics("nearest nbr", torch.tensor(cls[nn_states], device=DEV))
    if mp is not None:
        Z = torch.cat([rollout_patch(mp, lat, s0t[i:i + 256], at[i:i + 256]) for i in range(0, len(s0), 256)])
        patch_metrics("patch WM", Z)
    if mc is not None:
        Zc = rollout_cls(mc, lat, s0t, at)
        Zc = Zc * torch.tensor(lat.csd, device=DEV) + torch.tensor(lat.cmu, device=DEV)
        cls_metrics("CLS WM", Zc)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t0 = time.time()
    env = Env()
    lat = Latents(env)
    tr = np.load(OUT / "trans_train.npy")
    te = np.load(OUT / "trans_test.npy")
    mp = train_patch(lat, tr, log=print)
    torch.save(mp.state_dict(), OUT / "patch_wm_k256.pt")
    mc = train_cls(lat, tr)
    torch.save(mc.state_dict(), OUT / "cls_wm.pt")
    print(f"trained in {time.time() - t0:.0f}s")
    test_starts = np.unique(te[:, 0])
    train_starts = np.unique(tr[:, 0])
    R = eval_rollouts(env, lat, test_starts, mp, mc, tr)
    R["split"] = "test"
    Rtr = eval_rollouts(env, lat, train_starts, mp, mc, tr, n_seq=4)
    Rtr["split"] = "train"
    R = pd.concat([R, Rtr])
    R.to_csv(OUT / "rollout_metrics.csv", index=False)

    T = R[R.split == "test"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = (("patch", "mse", "patch MSE (standardised DINOv2 tokens)", ("copy", "nearest nbr", "patch WM")),
              ("patch", "top1", "retrieval top-1 (nearest real view = true view)", ("copy", "nearest nbr", "patch WM")),
              ("cls", "cos", "CLS cosine to the true next view", ("copy", "nearest nbr", "CLS WM")))
    for ax, (sp_, met, title, models) in zip(axs, panels):
        for m in models:
            d = T[(T.space == sp_) & (T.model == m)]
            ax.plot(d.step, d[met], "-o", color=MCOL[m], lw=2, ms=6, label=m)
        if sp_ == "patch" and met == "top1":
            d = T[(T.space == "cls") & (T.model == "CLS WM")]
            ax.plot(d.step, d.top1, "-o", color=MCOL["CLS WM"], lw=2, ms=6, label="CLS WM (by CLS)")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("rollout step (no teacher forcing)")
        ax.set_xticks(range(1, H + 1))
        C.style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Test cells ({len(test_starts)} start states x {N_SEQ} random 5-action sequences)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "comp765_rollout_error.png", dpi=130)
    print(R.pivot_table(index=["split", "space", "model"], columns="step", values=["mse", "cos", "top1"]).round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")
