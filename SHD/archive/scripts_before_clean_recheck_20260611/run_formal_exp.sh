#!/bin/bash
# SHD formal experiment — 6 modes × 20 epochs × 1 seed
# Launch: setsid bash run_formal_exp.sh > /dev/null 2>&1 &

set -e
cd /home/zy/zhaoyue/DH-SNN-main/SHD

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dhsnn

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export CUDA_VISIBLE_DEVICES=0

rm -rf results_shd/formal_gpu_v1
mkdir -p results_shd/formal_gpu_v1

LOG="results_shd/formal_gpu_v1/_progress.log"
echo "=== START $(date) ===" > "$LOG"

for mode in baseline_slow_only fastslow_default gamma_zero_control eta_zero_control fastslow_random_mask fastslow_block_mask; do
  case $mode in
    baseline_slow_only)   FW="--use_fast_weights 0 --mask_type random" ;;
    fastslow_default)     FW="--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random" ;;
    gamma_zero_control)   FW="--use_fast_weights 1 --gamma_fw 0.0 --eta_fw 0.001 --mask_type random" ;;
    eta_zero_control)     FW="--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.0 --mask_type random" ;;
    fastslow_random_mask) FW="--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random" ;;
    fastslow_block_mask)  FW="--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type block" ;;
  esac
  dir="results_shd/formal_gpu_v1/$mode/seed0"
  mkdir -p "$dir"
  echo "[$(date)] START $mode" | tee -a "$LOG"
  python main_dense_fastslow.py \
    --epochs 20 --seed 0 --batch_size 32 --device cuda --gpu_id 0 --deterministic 1 \
    --log_gpu_memory 1 --log_fast_diag 1 --eval_subset 500 \
    --train_dir ~/zhaoyue/DH-SNN-main/data/SHD/train_1ms \
    --test_dir ~/zhaoyue/DH-SNN-main/data/SHD/test_1ms \
    --save_dir "$dir" $FW >> "$dir/train.out" 2>&1
  echo "[$(date)] DONE  $mode (exit $?)" | tee -a "$LOG"
done

echo "[$(date)] ALL DONE — running aggregation" | tee -a "$LOG"
python aggregate_shd_results.py \
  --save_root results_shd/formal_gpu_v1 \
  --out_dir results_shd/formal_gpu_v1_summary 2>&1 | tee -a "$LOG"
echo "[$(date)] FINISHED" | tee -a "$LOG"
