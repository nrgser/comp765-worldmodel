#!/usr/bin/env bash
# Waits for the option-1 job (28_habit_planner.py) to free the GPU, then runs the fine-tuned DINOv2 control.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerfstudio
cd "$(dirname "$0")"
LOG="${LOG_DIR:-./logs}"
while kill -0 2933883 2>/dev/null; do sleep 60; done
echo "=== 31_finetune_dino started $(date)" >> $LOG/comp765v2_run_all.log
if python 31_finetune_dino.py > $LOG/comp765v2_31_finetune.log 2>&1; then
  echo "=== 31_finetune_dino finished $(date)" >> $LOG/comp765v2_run_all.log
else
  echo "!!! 31_finetune_dino FAILED $(date)" >> $LOG/comp765v2_run_all.log
fi
