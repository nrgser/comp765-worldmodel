"""Step 7: look at what the patch world model predicts.

There is no decoder: the model outputs DINOv2 tokens, not pixels. Two views of a prediction:
(a) the 16x16 token grid coloured by its first 3 PCA components (true vs predicted), and
(b) the real render whose tokens are nearest to the prediction (what the model "thinks" comes next).
Examples: test-cell transitions with a real move (not blocked), plus one 4-step rollout."""
import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from common import ACTIONS, C, DEV, FIG, OUT, SEED, Env, Latents, rollout_patch  # noqa: E402

P3 = importlib.import_module("03_plan")
N_EX = 5

env = Env()
lat = Latents(env)
mp, _ = P3.load_models(lat)
mp.float().eval()                       # load_models returns fp16 for planning; use fp32 here
te = np.load(OUT / "trans_test.npy")

# ---- PCA of all real tokens -> RGB, with one fixed scaling so true and predicted share colours
X = lat.P.reshape(-1, 384)
mu = X.mean(0)
_, _, Vt = np.linalg.svd(X[::7] - mu, full_matrices=False)
W = Vt[:3].T
Z = (X - mu) @ W
lo, hi = np.percentile(Z, 1, 0), np.percentile(Z, 99, 0)


def pca_rgb(tok):                       # tok: 256 x 384 (standardised)
    z = (tok - mu) @ W
    return np.clip((z - lo) / (hi - lo), 0, 1).reshape(16, 16, 3)


def render(s):
    return Image.open(C.RENDER_DIR / f"{env.name(s)}.png")


def nearest(pred):                      # pred: 256 x 384 -> (state, mse)
    d = ((lat.P - pred[None]) ** 2).mean((1, 2))
    return int(d.argmin()), d


rng = np.random.default_rng(SEED)
moves = te[te[:, 0] != te[:, 2]]
ex = moves[rng.choice(len(moves), N_EX, replace=False)]

# one multi-step rollout from a test start: 4 valid actions
s0 = int(ex[0, 0])
seq, s = [], s0
for _ in range(4):
    a = int(rng.choice(np.where(env.valid[s])[0]))
    seq.append(a)
    s = int(env.T[s, a])

cols = ["current view", "action", "true next view", "true next: DINOv2 tokens\n(PCA colours)",
        "predicted tokens\n(PCA colours)", "nearest real view\nto the prediction"]
rows = len(ex) + 1
fig, axs = plt.subplots(rows, 6, figsize=(18, 2.75 * rows), gridspec_kw=dict(width_ratios=[1.33, 0.45, 1.33, 1, 1, 1.33]))
for j, c in enumerate(cols):
    axs[0, j].set_title(c, fontsize=10)
n_right = 0


def draw_row(r, s_cur, label, s_true, pred):
    global n_right
    g, d = nearest(pred)
    ok = g == s_true
    n_right += ok
    rank = int((d < d[s_true]).sum()) + 1
    axs[r, 0].imshow(render(s_cur))
    axs[r, 0].set_xlabel(env.name(s_cur), fontsize=8)
    axs[r, 1].text(0.5, 0.5, label, ha="center", va="center", fontsize=10, wrap=True)
    axs[r, 2].imshow(render(s_true))
    axs[r, 2].set_xlabel(env.name(s_true), fontsize=8)
    axs[r, 3].imshow(pca_rgb(lat.P[s_true]), interpolation="nearest")
    axs[r, 4].imshow(pca_rgb(pred), interpolation="nearest")
    axs[r, 4].set_xlabel(f"MSE to true {((pred - lat.P[s_true]) ** 2).mean():.2f}", fontsize=8)
    axs[r, 5].imshow(render(g))
    axs[r, 5].set_xlabel(f"{env.name(g)}\n{'correct' if ok else f'wrong: true view ranks #{rank} of {env.n}'}",
                         fontsize=8, color="#1a7f37" if ok else "#b42318")


with torch.no_grad():
    for r, (s_, a_, s2_) in enumerate(ex):
        pred = rollout_patch(mp, lat, torch.tensor([s_], device=DEV), torch.tensor([[a_]], device=DEV))[0, 0].cpu().numpy()
        draw_row(r, int(s_), f"{ACTIONS[a_]}\n(1 step)", int(s2_), pred)
    preds = rollout_patch(mp, lat, torch.tensor([s0], device=DEV), torch.tensor([seq], device=DEV))[0].cpu().numpy()
    draw_row(rows - 1, s0, "4 steps:\n" + "\n".join(ACTIONS[a] for a in seq), s, preds[-1])

for ax in axs.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.suptitle("Patch world model on held-out cells: it predicts DINOv2 tokens, not pixels. "
             "Shown: the tokens as PCA colours, and the real view whose tokens are nearest.", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "comp765_prediction_examples.png", dpi=110)
print(f"nearest view correct in {n_right}/{rows} rows; wrote {FIG / 'comp765_prediction_examples.png'}")
