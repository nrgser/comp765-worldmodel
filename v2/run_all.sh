#!/usr/bin/env bash
# Runs every v2 step unattended, one after another (each is resumable, so re-running continues where it stopped).
#   tmux new -d -s c765v2 "bash run_all.sh"
# Progress: outputs/logs/comp765v2_run_all.log, and one log per step: outputs/logs/comp765v2_<step>.log
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerfstudio
cd "$(dirname "$0")"
unset COMP765V2_FAST COMP765V2_OUT
LOG="${LOG_DIR:-./logs}"
echo "=== waiting for the render $(date)" >> $LOG/comp765v2_run_all.log
until grep -q "views_on_disk" $LOG/comp765v2_10_render.log 2>/dev/null; do
  if grep -q "Traceback" $LOG/comp765v2_10_render.log 2>/dev/null; then
    echo "!!! render failed, see comp765v2_10_render.log $(date)" >> $LOG/comp765v2_run_all.log; exit 1
  fi
  sleep 60
done
for s in 11_features 12_env 13_train 14_plan 15_humans 16_topk 17_lewm; do
  echo "=== $s started $(date)" >> $LOG/comp765v2_run_all.log
  if ! python $s.py > $LOG/comp765v2_$s.log 2>&1; then
    echo "!!! $s FAILED $(date), see comp765v2_$s.log" >> $LOG/comp765v2_run_all.log; exit 1
  fi
  echo "=== $s finished $(date)" >> $LOG/comp765v2_run_all.log
done
echo "=== ALL DONE $(date)" >> $LOG/comp765v2_run_all.log
