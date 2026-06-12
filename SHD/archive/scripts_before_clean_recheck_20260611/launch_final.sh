#!/bin/bash
# 3 modes, train + noise(4) + speed(3) + speaker(2x2) evaluation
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
mkdir -p "$SAVE"
LOG="$SAVE/_progress.log"

MODES=(
  "baseline_slow_only:--use_fast_weights 0 --mask_type random"
  "fastslow_default:--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random"
  "fastslow_random_mask:--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random"
)

for entry in "${MODES[@]}"; do
  MODE="${entry%%:*}"; FW="${entry##*:}"
  TDIR="$SAVE/train/$MODE/seed0"
  CKPT="$TDIR/model_final.pth"

  # Train (skip if checkpoint exists)
  if [ ! -f "$CKPT" ]; then
    echo "[$(date)] TRAIN $MODE" | tee -a "$LOG"
    python main_dense_fastslow.py \
      --epochs 20 --seed 0 --batch_size 32 --device cuda --gpu_id 0 --deterministic 1 \
      --log_gpu_memory 0 --log_fast_diag 0 --eval_subset 500 --overwrite 1 \
      --train_dir "$TRAIN" --test_dir "$TEST" --save_dir "$TDIR" $FW \
      > "$TDIR/train.out" 2>&1
    echo "[$(date)] TRAIN_DONE $MODE" | tee -a "$LOG"
  else
    echo "[$(date)] SKIP_TRAIN $MODE (checkpoint exists)" | tee -a "$LOG"
  fi

  # Noise eval (4 conditions)
  echo "[$(date)] NOISE $MODE" | tee -a "$LOG"
  python eval_simple.py --ckpt "$CKPT" --mode "$MODE" $FW \
    --seed 0 --batch_size 32 --gpu_id 0 --test_dir "$TEST" \
    --save_dir "$SAVE" >> "$SAVE/${MODE}_eval.out" 2>&1

  echo "[$(date)] DONE $MODE" | tee -a "$LOG"
done

echo "[$(date)] ALL DONE" | tee -a "$LOG"
