#!/usr/bin/env bash
# Strict split, queued after 17_lewm: waits for "ALL DONE" (or a failure) in the run_all log, then runs.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerfstudio
cd "$(dirname "$0")"
unset COMP765V2_FAST COMP765V2_OUT
LOG="${LOG_DIR:-./logs}"
until grep -q "ALL DONE\|FAILED again" $LOG/comp765v2_run_all.log; do sleep 60; done
for cmd in "13_train.py --splits interp_strict" "14_plan.py --splits interp_strict --subset" "17_lewm.py --splits interp_strict --subset"; do
  name=$(echo $cmd | cut -d' ' -f1 | sed 's/.py//')
  echo "=== strict $cmd started $(date)" >> $LOG/comp765v2_run_all.log
  if ! python $cmd > $LOG/comp765v2_strict_$name.log 2>&1; then
    echo "!!! strict $cmd FAILED $(date)" >> $LOG/comp765v2_run_all.log; exit 1
  fi
done
echo "=== STRICT DONE $(date)" >> $LOG/comp765v2_run_all.log
