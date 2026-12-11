"""Encoder x head swap figure: which part of the world model explains the planning gap?

Shows the four strict-split models as wiring between three encoders and two world-model heads, with their
next-view accuracy and planning success. Same colours as comp765_bar_key.png.
Writes outputs/figures/comp765_encoder_head_swap.png and .pdf."""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

from dense import FIG, OUT  # noqa: E402

INK, MUTE = "#121212", "#5b6670"
C_PATCH, C_JEPA, C_FROZ, C_FT = "#2e6f8e", "#e3120b", "#1fae78", "#6150d6"  # as in comp765_bar_key.png

# strict split, 3 seeds (master_table.md)
RES = {
    1: ("DINO-WM", "frozen DINOv2 + patch head", "57%", "70%", C_PATCH),
    2: ("Frozen DINOv2 + JEPA head", "new control", "26%", "86%", C_FROZ),
    3: ("Fine-tuned DINOv2 + JEPA head", "new control, best", "84.5%", "90%", C_FT),
    4: ("JEPA (LeWM)", "ViT-Tiny from scratch + JEPA head", "40%", "85%", C_JEPA),
}

W, H = 150, 64
fig = plt.figure(figsize=(15, 6.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, title, subs=(), ec=INK, ls="-", lw=1.8, fc="#ffffff", fs=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                ec=ec, fc=fc, ls=ls, lw=lw))
    n = len(subs)
    top = y + h / 2 + 1.1 * n
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)
    for i, s in enumerate(subs):
        ax.text(x + w / 2, top - 2.3 * (i + 1), s, ha="center", va="center", fontsize=8.8, color=MUTE)


def arrow(p, q, color, rad=0.0, lw=2.2, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=5))


def tag(x, y, k, color):
    ax.add_patch(Circle((x, y), 1.35, fc=color, ec="none", zorder=7))
    ax.text(x, y, str(k), ha="center", va="center", fontsize=9.5, fontweight="bold", color="white", zorder=8)


ax.text(2, 61.5, "Same frozen eyes, different head: the head explains the planning gap",
        fontsize=15, fontweight="bold", color=INK, va="center")
ax.text(2, 58.6, "Four world models built from three encoders and two heads; planner and data identical for all four",
        fontsize=10, color=MUTE, va="center")

# column headers
for x, s in [(10, "observation"), (33, "encoder (the eyes)"), (77, "world-model head (the imagination)"),
             (119, "result on never-seen views (strict split)")]:
    ax.text(x, 54.5, s, ha="center", va="center", fontsize=10, color=MUTE, style="italic")

# input view
src = os.environ.get("DECKIMG_DIR", "deckimg") + "/view_start.png"
try:
    im = np.asarray(Image.open(src))
    ia = fig.add_axes([3 / W, 23 / H, 14 / W, 13 / H])
    ia.imshow(im, aspect="auto")
    ia.set_xticks([])
    ia.set_yticks([])
except OSError:
    box(3, 23, 14, 13, "NeRF view")
ax.text(10, 20.5, "NeRF render $o_t$", ha="center", fontsize=9.5, color=INK)
ax.text(10, 18.6, "224×224×3", ha="center", fontsize=8.5, color=MUTE)

# encoders
EX, EW, EH = 22, 22, 9
ey = {"froz": 42, "ft": 26, "tiny": 10}
box(EX, ey["froz"], EW, EH, "DINOv2 ViT-S/14", ("frozen: pretrained,", "never updated"), ec=C_PATCH, ls="--", lw=2)
box(EX, ey["ft"], EW, EH, "DINOv2 ViT-S/14", ("fine-tuned on the aisle", "(starts pretrained, lr 1e-5)"), ec=C_FT, lw=2.2)
box(EX, ey["tiny"], EW, EH, "ViT-Tiny", ("trained from scratch", "on the aisle"), ec=C_JEPA, lw=2.2)
ax.plot([17.8, 19.5], [29.5, 29.5], color=INK, lw=1.3)
ax.plot([19.5, 19.5], [ey["tiny"] + EH / 2, ey["froz"] + EH / 2], color=INK, lw=1.3)
for k in ey.values():
    arrow((19.5, k + EH / 2), (EX - 0.4, k + EH / 2), INK, lw=1.3)

# heads
HX, HW = 62, 30
box(HX, 42, HW, 9, "Patch head (DINO-WM)", ("256 patch tokens × 384", "predicts all 256 next tokens"), ec=C_PATCH, lw=2)
box(HX, 8, HW, 24, "JEPA head (LeWM recipe)",
    ("one 384-d summary (CLS)", "→ projector (Linear + BatchNorm)", "→ 192-d latent",
     "→ 6-block action-conditioned predictor", "loss: next-latent MSE + 0.1 × SIGReg"),
    ec=C_JEPA, lw=2.2, fc="#fdf1f0")

# wiring: encoder -> head
ex = EX + EW + 0.4
arrow((ex, ey["froz"] + 6), (HX - 0.4, 47.5), C_PATCH)                       # 1 DINO-WM
arrow((ex, ey["froz"] + 3), (HX - 0.4, 27), C_FROZ, rad=-0.12)               # 2 frozen + JEPA head
arrow((ex, ey["ft"] + EH / 2), (HX - 0.4, 21), C_FT, rad=0.05)               # 3 fine-tuned + JEPA head
arrow((ex, ey["tiny"] + EH / 2), (HX - 0.4, 14), C_JEPA)                     # 4 JEPA
tag(52, 48.6, 1, C_PATCH)
tag(54.6, 36.2, 2, C_FROZ)
tag(52, 26.3, 3, C_FT)
tag(52, 15.7, 4, C_JEPA)

# results column
RX = 95
for k, yy in zip([1, 2, 3, 4], [48, 37, 26, 15]):
    name, sub, nv, pl, col = RES[k]
    best = k == 3
    if best:
        ax.add_patch(FancyBboxPatch((RX - 2.2, yy - 4.2), 52, 8.4, boxstyle="round,pad=0.2,rounding_size=1.2",
                                    ec=C_FT, fc="#efedfb", lw=2))
    tag(RX, yy, k, col)
    ax.text(RX + 2.6, yy + 1.3, name, fontsize=10.5, fontweight="bold", color=INK, va="center")
    ax.text(RX + 2.6, yy - 1.6, sub, fontsize=8.8, color=MUTE, va="center")
    ax.text(RX + 40, yy, nv, fontsize=12, color=INK, va="center", ha="right", fontweight="bold" if best else "normal")
    ax.text(RX + 48, yy, pl, fontsize=12, color=INK, va="center", ha="right", fontweight="bold")
ax.text(RX + 40, 52, "next view", fontsize=8.8, color=MUTE, ha="right")
ax.text(RX + 48, 52, "planning", fontsize=8.8, color=MUTE, ha="right")
# heads -> results (to the planner)
ax.text(119, 9.5, "all four plan with the same CEM planner (128 plans × 16 moves, 4 rounds)", fontsize=8.5,
        color=MUTE, ha="center", va="center")

# reading
ax.text(2, 3.2, "Read it as:  ① → ② keeps the frozen eyes and swaps only the head: planning 70% → 86%, as good as ④ JEPA (85%).  "
        "③ lets the eyes adapt too: best next-view prediction and best planning.",
        fontsize=10, color=INK, va="center")
ax.text(2, 0.9, "Strict split (test views never in training), 3 seeds, 300 planning episodes; next view = top-1 accuracy on real moves "
        "(chance 0.06%). Gaps among ②–④ are within the 95% CIs.", fontsize=8.5, color=MUTE, va="center")

for ext in ("png", "pdf"):
    fig.savefig(FIG / f"comp765_encoder_head_swap.{ext}", dpi=200)
print("wrote", FIG / "comp765_encoder_head_swap.png")
_ = OUT
