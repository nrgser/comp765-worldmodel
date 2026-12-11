"""COMP 765 v2: shared paths and constants for the dense (0.25 m x 16 yaw) aisle world.

Location: a single store, SA / SB / SC pilot aisle (NeRF zones 1-3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # comp765_wm (common.py)
sys.path.insert(0, str(HERE.parents[2]))       # repo root (worldmodel package)
from worldmodel import config as C  # noqa: E402  (puts scripts/ on sys.path; C.sp, C.hp)

sp, hp = C.sp, C.hp

STEP_M = 0.25                                   # lattice spacing; old 0.5 m cell centres (x.25 / x.75) are lattice points
N_YAW = 16
YAWS = np.arange(N_YAW) * 360.0 / N_YAW         # 0, 22.5, ...
IMG = 224                                       # rendered directly at the DINOv2 input size
FX = 320.0 * IMG / 640                          # = 112: same field of view as the old 640x480 frame squashed to 224x224
FY = 320.0 * IMG / 480                          # = 149.33
SEEDS = (7, 8, 9)

import os  # noqa: E402

FAST = os.environ.get("COMP765V2_FAST") == "1"  # smoke-test mode: tiny settings, separate output folder
OUT = Path(os.environ["COMP765V2_OUT"]) if os.environ.get("COMP765V2_OUT") else C.WM_DIR / "comp765" / "v2"
RENDER_DIR = sp.OUTPUTS / "salience" / "pilot_dense" / "renders"
FIG = C.FIGURES
LOGS = sp.OUTPUTS / "logs"
for d in (OUT, RENDER_DIR, LOGS):
    d.mkdir(parents=True, exist_ok=True)

OLD_OUT = C.WM_DIR / "comp765"                  # v1 results (kept untouched)
CANDIDATES_CSV = OUT / "candidates.csv"         # every lattice view considered, with validity diagnostics
VIEWS_CSV = OUT / "views.csv"                   # rendered (valid) views
FEATURES_NPZ = OUT / "view_features.npz"
MAPS_NPZ = OUT / "attention_maps16.npz"


def lattice_ij(x, y):
    return int(round(x / STEP_M)), int(round(y / STEP_M))


def stem(zone, i, j, yaw):
    return f"{zone}_i{i:03d}_j{j:+04d}_y{int(round(yaw * 10)):04d}"


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
