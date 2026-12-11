# Latent world models for planning in a NeRF-rendered store aisle (COMP 765)

Code for a course project that trains action-conditioned latent world models on NeRF renders of one
store aisle and plans with them (CEM-MPC) to reach shelves, then compares the planned routes with real
shopper trajectories.

**Code only.** The store data is private and not included: NeRF models and renders, the store layout,
shopper tracking data, and every derived file (features, splits, checkpoints, figures). The scripts
therefore do not run as is; they are shared for reading. Shelves are named `SA`, `SB` and `SC`, and
the LERF text queries `query_a`, `query_b` and `query_c`; the mapping to the real layout ids (`AISLE`,
`SHELVES`, `GOAL_SPEC`) is left empty on purpose.

## Layout

| Path | What it is |
|---|---|
| `common.py`, `01`–`07` | First version: sparse grid of views, DINOv2 patch world model, CEM planner, attention-selected tokens, comparison with shoppers |
| `v2/dense.py`, `v2/wm2.py` | Second version: dense 0.25 m × 16-heading environment, splits, goal sets, models and the planner |
| `v2/10`–`v2/14` | Dense renders → features → environment and splits → training → planning |
| `v2/17_lewm.py`, `v2/31_finetune_dino.py` | JEPA world model (LeWorldModel-style) and fine-tuned DINOv2 + JEPA head |
| `v2/15`, `v2/21`, `v2/28`–`v2/29`, `v2/33`–`v2/37` | Planner vs shoppers: first-move agreement, habit cost, learned shopper policy, path evaluation |
| `v2/16`, `v2/20`, `v2/24`–`v2/25` | Attention-selected tokens, bounds, distance and action signal tests |
| `v2/18`, `v2/19`, `v2/22`, `v2/23`, `v2/26`, `v2/27`, `v2/30`, `v2/32`, `v2/38` | Report tables, figures and videos |
| `v2/run_*.sh` | Full pipeline runs (set `LOG_DIR`) |

## Models compared

1. Frozen DINOv2 ViT-S/14 patch features + transformer patch predictor (DINO-WM-style)
2. Frozen DINOv2 CLS token + JEPA head
3. Fine-tuned DINOv2 CLS token + JEPA head
4. ViT-Tiny trained from scratch + JEPA head with SIGReg (LeWorldModel-style)

Each is trained with 3 seeds; planning uses the same CEM-MPC planner for all models.

## Results tables (`results/`)

Aggregate outputs only (no per-visit rows, ids or dates); shelves renamed `SA` / `SB` / `SC`.

| File | From | Contents |
|---|---|---|
| `path_eval.csv`, `path_eval.json` | `v2/36_path_eval.py` | Path-level metrics with 95% CIs per planner and shopper group; selected hyper-parameters and validation results |
| `path_eval_sensitivity.csv`, `path_eval_combined.csv` | `v2/37_path_eval_sensitivity.py` | Sensitivity rows, and the combined table without duplicates |
| `distance_signal.csv` / `.json` | `v2/24_distance_signal.py` | Latent distance vs shortest-path distance (Spearman rho, CI) per split, goal and encoder |
| `action_signal.csv` / `.json` | `v2/25_action_signal.py` | Correct-action selection accuracy per split and model |
| `shopper_policy.json`, `shopper_policy_sweep.csv` | `v2/29_shopper_policy.py` | Learned shopper policy: next-move accuracy, planner-with-prior results, weight sweep and selected weight |
| `habit_planner.json`, `habit_sweep.csv` | `v2/28_habit_planner.py` | Habit-cost planner: validation sweep and selected weight |

## Requirements

Python 3.10, see `requirements.txt` (PyTorch 2.1 with CUDA). The scripts also import the project's
private data pipeline (`worldmodel.config`, the salience and shelf-approach pipelines), which is not
part of this repository.
