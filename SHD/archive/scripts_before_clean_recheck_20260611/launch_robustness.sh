#!/bin/bash
# Launch all 6 modes sequentially. Each mode: train once → eval all conditions.
# Usage: setsid bash launch_robustness.sh > /dev/null 2>&1 &

set -e
cd /home/zy/zhaoyue/DH-SNN-main/SHD
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dhsnn
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export PYTHONUNBUFFERED=1

SAVE="results_shd/robustness_v1"
TRAIN=~/zhaoyue/DH-SNN-main/data/SHD/train_1ms
TEST=~/zhaoyue/DH-SNN-main/data/SHD/test_1ms
LOG="$SAVE/_progress.log"
mkdir -p "$SAVE"

MODES=(
  "baseline_slow_only       --use_fast_weights 0 --mask_type random --gamma_fw 0.1 --eta_fw 0.001"
  "fastslow_default         --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random"
  "fastslow_random_mask     --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random"
)

echo "[$(date)] START" | tee "$LOG"

for entry in "${MODES[@]}"; do
  MODE="${entry%% *}"; FW="${entry#* }"
  echo "[$(date)] START $MODE" | tee -a "$LOG"
  python eval_robustness_all.py \
    --mode "$MODE" $FW \
    --epochs 20 --seed 0 --batch_size 32 --gpu_id 0 \
    --train_dir "$TRAIN" --test_dir "$TEST" --save_root "$SAVE" \
    > "$SAVE/${MODE}.out" 2>&1
  echo "[$(date)] DONE  $MODE (exit $?)" | tee -a "$LOG"
done

echo "[$(date)] ALL DONE" | tee -a "$LOG"
