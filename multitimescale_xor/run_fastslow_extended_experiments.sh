#!/bin/bash
# ============================================================================
# Fast-Slow Weights Extended Experiments Runner
#
# Usage:
#   bash run_fastslow_extended_experiments.sh exp1    # multi-seed baseline
#   bash run_fastslow_extended_experiments.sh exp2    # long delay
#   bash run_fastslow_extended_experiments.sh exp3    # high noise
#   bash run_fastslow_extended_experiments.sh exp4    # hyperparameter search
#   bash run_fastslow_extended_experiments.sh all     # all experiments
#
# Overwrite existing:  bash run_fastslow_extended_experiments.sh exp1 --overwrite
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RESULTS_BASE="results_fastslow_extended"
FAILED_LOG="${RESULTS_BASE}/failed_runs.txt"
PYTHON_SCRIPT="multi_xor_snn_fastslow.py"

# ---- conda setup -------------------------------------------------------
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate dhsnn 2>/dev/null || echo "Warning: could not activate dhsnn env"
fi

# ---- GPU setup ----------------------------------------------------------
if [ -n "${CUDA_VISIBLE_DEVICES}" ]; then
    GPU_ID="${CUDA_VISIBLE_DEVICES}"
elif nvidia-smi -L &>/dev/null; then
    GPU_ID=0
    export CUDA_VISIBLE_DEVICES=0
else
    GPU_ID=""
    echo "No GPU found, using CPU"
fi

echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-none}"

# ---- flags --------------------------------------------------------------
OVERWRITE=0
if [[ "$*" == *"--overwrite"* ]]; then
    OVERWRITE=1
fi

# ---- helpers ------------------------------------------------------------
run_one() {
    local exp_name="$1"
    local mode_name="$2"
    local seed="$3"
    local save_subdir="$4"
    shift 4
    local extra_args=("$@")

    local save_dir="${RESULTS_BASE}/${exp_name}/${mode_name}/seed${seed}"
    local train_out="${save_dir}/train.out"

    if [ "$OVERWRITE" -eq 0 ] && [ -f "${save_dir}/log.csv" ]; then
        # Check if log.csv is complete (51 lines = 1 header + 50 epochs)
        local lines=$(wc -l < "${save_dir}/log.csv" 2>/dev/null || echo 0)
        if [ "$lines" -ge 51 ]; then
            echo "  [SKIP] ${save_dir} already complete ($lines lines). Use --overwrite to overwrite."
            return 0
        else
            echo "  [RETRY] ${save_dir} incomplete ($lines lines), retrying..."
        fi
    fi

    mkdir -p "${save_dir}"

    local max_retries=3
    local attempt=1
    while [ $attempt -le $max_retries ]; do
        echo "  [RUN]  ${save_dir} (attempt ${attempt}/${max_retries})"
        if python "$PYTHON_SCRIPT" \
            --seed "$seed" \
            --save_dir "$save_dir" \
            --overwrite 0 \
            "${extra_args[@]}" \
            > "$train_out" 2>&1; then
            # Verify completion
            local lines=$(wc -l < "${save_dir}/log.csv" 2>/dev/null || echo 0)
            if [ "$lines" -ge 51 ]; then
                echo "  [OK]   ${save_dir} ($lines lines)"
                return 0
            else
                echo "  [INCOMPLETE] ${save_dir} ($lines lines), retry $attempt/$max_retries"
            fi
        else
            echo "  [FAIL] ${save_dir} (attempt ${attempt}/${max_retries})" | tee -a "$FAILED_LOG"
        fi
        # Clean up partial results before retry
        rm -f "${save_dir}/log.csv" "${save_dir}/fast_stats.csv"
        attempt=$((attempt + 1))
        sleep 2
    done
    echo "  [GAVEUP] ${save_dir} after $max_retries attempts" | tee -a "$FAILED_LOG"
    return 1
}

# ============================================================================
#  Experiment 1: Multi-seed baseline comparison
# ============================================================================
run_exp1() {
    echo ""
    echo "============================================================"
    echo " Experiment 1: Multi-Seed Baseline Comparison (5 seeds × 5 modes)"
    echo "============================================================"

    local -a SEEDS=(1 2 3 4 5)
    local COMMON="--epochs 50 --branch 2 --batch_size 500 --noise_rate 0.01 --time_steps 100 --remain_time 5 --coding_time 10 --start_time 10 --log_fast_stats 1 --overwrite ${OVERWRITE}"

    for seed in "${SEEDS[@]}"; do
        echo ""
        echo "--- Seed ${seed} ---"

        # A. baseline
        run_one "exp1_baseline" "baseline" "$seed" "" \
            $COMMON --use_fast_weights 0 || true

        # B. fastslow
        run_one "exp1_baseline" "fastslow" "$seed" "" \
            $COMMON --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 || true

        # C. ablation_no_update
        run_one "exp1_baseline" "ablation_no_update" "$seed" "" \
            $COMMON --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 --disable_fast_update 1 || true

        # D. gamma_zero
        run_one "exp1_baseline" "gamma_zero" "$seed" "" \
            $COMMON --use_fast_weights 1 --gamma_fw 0.0 --eta_fw 0.001 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 || true

        # E. eta_zero
        run_one "exp1_baseline" "eta_zero" "$seed" "" \
            $COMMON --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.0 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 || true
    done
}

# ============================================================================
#  Experiment 2: Long delay
# ============================================================================
run_exp2() {
    echo ""
    echo "============================================================"
    echo " Experiment 2: Long Delay (5 seeds × 3 modes)"
    echo "============================================================"

    local -a SEEDS=(1 2 3 4 5)
    local COMMON="--epochs 50 --branch 2 --batch_size 500 --noise_rate 0.01 --time_steps 200 --remain_time 20 --coding_time 10 --start_time 10 --log_fast_stats 1 --overwrite ${OVERWRITE}"

    for seed in "${SEEDS[@]}"; do
        echo ""
        echo "--- Seed ${seed} ---"

        run_one "exp2_longdelay" "baseline" "$seed" "" \
            $COMMON --use_fast_weights 0 || true

        run_one "exp2_longdelay" "fastslow" "$seed" "" \
            $COMMON --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 || true

        run_one "exp2_longdelay" "ablation_no_update" "$seed" "" \
            $COMMON --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 --disable_fast_update 1 || true
    done
}

# ============================================================================
#  Experiment 3: High noise
# ============================================================================
run_exp3() {
    echo ""
    echo "============================================================"
    echo " Experiment 3: High Noise (5 seeds × 3 modes × 2 noise levels)"
    echo "============================================================"

    local -a SEEDS=(1 2 3 4 5)

    for noise in 0.05 0.10; do
        local exp_name="exp3_noise$(echo $noise | sed 's/\.//')"
        local COMMON="--epochs 50 --branch 2 --batch_size 500 --noise_rate ${noise} --time_steps 100 --remain_time 5 --coding_time 10 --start_time 10 --log_fast_stats 1 --overwrite ${OVERWRITE}"

        echo ""
        echo "=== Noise rate: ${noise} ==="

        for seed in "${SEEDS[@]}"; do
            echo ""
            echo "--- Seed ${seed} ---"

            run_one "$exp_name" "baseline" "$seed" "" \
                $COMMON --use_fast_weights 0 || true

            run_one "$exp_name" "fastslow" "$seed" "" \
                $COMMON --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 || true

            run_one "$exp_name" "ablation_no_update" "$seed" "" \
                $COMMON --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 --disable_fast_update 1 || true
        done
    done
}

# ============================================================================
#  Experiment 4: Hyperparameter search
# ============================================================================
run_exp4() {
    echo ""
    echo "============================================================"
    echo " Experiment 4: Hyperparameter Search (3 seeds × 12 configs)"
    echo "============================================================"

    local -a SEEDS=(1 2 3)
    local COMMON_BASE="--epochs 50 --branch 2 --batch_size 500 --noise_rate 0.01 --time_steps 100 --remain_time 5 --coding_time 10 --start_time 10 --log_fast_stats 1 --overwrite ${OVERWRITE}"

    # Phase 4a: search gamma_fw
    echo ""
    echo "=== Phase 4a: gamma_fw search ==="
    for gamma in 0.05 0.1 0.2 0.5; do
        local COMMON="$COMMON_BASE --use_fast_weights 1 --eta_fw 0.001 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 --gamma_fw ${gamma}"
        for seed in "${SEEDS[@]}"; do
            run_one "exp4_hparam" "gamma${gamma}" "$seed" "" $COMMON || true
        done
    done

    # Phase 4b: search eta_fw (using best gamma determined later; default gamma=0.1)
    echo ""
    echo "=== Phase 4b: eta_fw search ==="
    for eta in 0.0005 0.001 0.005 0.01; do
        local COMMON="$COMMON_BASE --use_fast_weights 1 --gamma_fw 0.1 --lambda_fw 0.95 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 --eta_fw ${eta}"
        for seed in "${SEEDS[@]}"; do
            run_one "exp4_hparam" "eta${eta}" "$seed" "" $COMMON || true
        done
    done

    # Phase 4c: search lambda_fw
    echo ""
    echo "=== Phase 4c: lambda_fw search ==="
    for lam in 0.8 0.9 0.95 0.99; do
        local COMMON="$COMMON_BASE --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --rho_pre 0.9 --rho_post 0.9 --fast_clip 1.0 --lambda_fw ${lam}"
        for seed in "${SEEDS[@]}"; do
            run_one "exp4_hparam" "lambda${lam}" "$seed" "" $COMMON || true
        done
    done
}

# ============================================================================
#  Main
# ============================================================================

mkdir -p "$RESULTS_BASE"
> "$FAILED_LOG"

START_TIME=$(date +%s)

case "${1:-exp1}" in
    exp1)   run_exp1 ;;
    exp2)   run_exp2 ;;
    exp3)   run_exp3 ;;
    exp4)   run_exp4 ;;
    all)
        run_exp1
        run_exp2
        run_exp3
        run_exp4
        ;;
    *)
        echo "Usage: $0 {exp1|exp2|exp3|exp4|all} [--overwrite]"
        exit 1
        ;;
esac

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

# ---- summary ------------------------------------------------------------
echo ""
echo "============================================================"
echo " ALL DONE"
echo "============================================================"

SUCCESS_COUNT=$(find "$RESULTS_BASE" -name 'log.csv' | wc -l)
FAIL_COUNT=$(wc -l < "$FAILED_LOG" 2>/dev/null || echo 0)

echo "Successful runs : ${SUCCESS_COUNT}"
echo "Failed runs     : ${FAIL_COUNT}"
echo "Elapsed time    : ${ELAPSED}s (~$((ELAPSED / 60)) min)"
echo ""
echo "Results directory: ${RESULTS_BASE}/"
echo "Failed runs log : ${FAILED_LOG}"
