#!/usr/bin/env bash
set -euo pipefail

SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      SMOKE="$2"
      shift 2
      ;;
    --smoke=*)
      SMOKE="${1#*=}"
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_PYTHON="/home/zy/miniconda3/envs/dhsnn/bin/python"
if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x "$DEFAULT_PYTHON" ]]; then
  PYTHON_BIN="$DEFAULT_PYTHON"
else
  PYTHON_BIN="python3"
fi

if [[ "$SMOKE" == "1" ]]; then
  RESULT_ROOT="$ROOT_DIR/results_smoke"
  EXPERT_STEPS=5000
  TRAIN_EP=20
  VAL_EP=5
  TEST_EP=5
  STUDENT_EPOCHS=3
  EVAL_EP=5
  ROBUST_SMOKE=1
else
  RESULT_ROOT="$ROOT_DIR/results"
  EXPERT_STEPS=100000
  TRAIN_EP=500
  VAL_EP=100
  TEST_EP=100
  STUDENT_EPOCHS=100
  EVAL_EP=50
  ROBUST_SMOKE=0
fi

SEED=0
DEVICE=cuda
MODES=(mlp_student snn_slow_only snn_fastslow_random_mask gamma_zero_control eta_zero_control)
mkdir -p "$RESULT_ROOT"/{expert,datasets,students,eval/clean,eval/robustness,reports}

run_step() {
  local name="$1"
  local sentinel="$2"
  local logfile="$3"
  shift 3
  if [[ -f "$sentinel" ]]; then
    echo "[skip] $name -> $sentinel"
    return 0
  fi
  echo "[run] $name"
  mkdir -p "$(dirname "$logfile")"
  "$@" >"$logfile" 2>&1
}

run_step "check env" "$RESULT_ROOT/.check_env.done" "$RESULT_ROOT/run_check_env.out" \
  "$PYTHON_BIN" "$ROOT_DIR/scripts/00_check_env.py" --device "$DEVICE"
touch "$RESULT_ROOT/.check_env.done"

run_step "train expert" "$RESULT_ROOT/expert/expert_eval.csv" "$RESULT_ROOT/expert/train.out" \
  "$PYTHON_BIN" "$ROOT_DIR/scripts/01_train_expert.py" \
  --save_dir "$RESULT_ROOT/expert" --timesteps "$EXPERT_STEPS" --eval_episodes "$EVAL_EP" \
  --seed "$SEED" --device "$DEVICE"

run_step "collect expert data" "$RESULT_ROOT/datasets/dataset_stats.json" "$RESULT_ROOT/datasets/run.out" \
  "$PYTHON_BIN" "$ROOT_DIR/scripts/02_collect_expert_data.py" \
  --expert_path "$RESULT_ROOT/expert/ppo_pendulum_seed${SEED}.zip" \
  --save_dir "$RESULT_ROOT/datasets" \
  --n_episodes_train "$TRAIN_EP" --n_episodes_val "$VAL_EP" --n_episodes_test "$TEST_EP" \
  --seed "$SEED" --device "$DEVICE"

run_step "train students" "$RESULT_ROOT/students/eta_zero_control/seed${SEED}/model_best.pth" "$RESULT_ROOT/students/train.out" \
  "$PYTHON_BIN" "$ROOT_DIR/scripts/03_train_students.py" \
  --dataset_dir "$RESULT_ROOT/datasets" --save_root "$RESULT_ROOT/students" \
  --modes "${MODES[@]}" --epochs "$STUDENT_EPOCHS" --batch_size 256 --seed "$SEED" --device "$DEVICE"

run_step "clean eval" "$RESULT_ROOT/eval/clean/eta_zero_control/seed${SEED}/clean_eval.csv" "$RESULT_ROOT/eval/clean/run.out" \
  "$PYTHON_BIN" "$ROOT_DIR/scripts/04_eval_clean.py" \
  --dataset_dir "$RESULT_ROOT/datasets" --student_root "$RESULT_ROOT/students" \
  --save_root "$RESULT_ROOT/eval/clean" --modes "${MODES[@]}" \
  --n_eval_episodes "$EVAL_EP" --seed "$SEED" --device "$DEVICE"

run_step "robustness eval" "$RESULT_ROOT/eval/robustness/noise_0.05/eta_zero_control/seed${SEED}/robustness_eval.csv" "$RESULT_ROOT/eval/robustness/run.out" \
  "$PYTHON_BIN" "$ROOT_DIR/scripts/05_eval_robustness.py" \
  --dataset_dir "$RESULT_ROOT/datasets" --student_root "$RESULT_ROOT/students" \
  --expert_path "$RESULT_ROOT/expert/ppo_pendulum_seed${SEED}.zip" \
  --save_root "$RESULT_ROOT/eval/robustness" --modes "${MODES[@]}" \
  --n_eval_episodes "$EVAL_EP" --seed "$SEED" --device "$DEVICE" --smoke "$ROBUST_SMOKE"

run_step "aggregate report" "$RESULT_ROOT/reports/STAGE1_PENDULUM_REPORT.md" "$RESULT_ROOT/reports/run.out" \
  "$PYTHON_BIN" "$ROOT_DIR/scripts/06_aggregate_results.py" --result_root "$RESULT_ROOT"

echo "Stage 1 complete. result_root=$RESULT_ROOT"
