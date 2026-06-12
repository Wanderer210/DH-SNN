# SHD Experiment Layout

This document records the current official SHD Fast-Slow Weights experiment workflow after the cleanup on 2026-06-11.

## Current Formal Workflow

The current formal conclusion must be based on the recheck protocol, not on older smoke or exploratory runs.

Current official inputs and outputs:

- Checkpoint root: `results_shd/clean_recheck_v1/train/`
- Fixed full test subset: `results_shd/clean_recheck_v1/test_subset_full.json`
- Fixed smoke subset: `results_shd/clean_recheck_v1/test_subset_500_seed0.json`
- Clean recheck results: `results_shd/clean_recheck_v1/`
- Clean summary: `results_shd/clean_recheck_v1_summary/`
- Robustness recheck results: `results_shd/robustness_recheck_v1/`
- Robustness summary and report: `results_shd/robustness_recheck_v1_summary/`

The checkpoint mask must come from the checkpoint buffer (`dense_1.mask`), not from random reconstruction during evaluation.

## Clean Recheck

Core scripts:

- `inspect_formal_runs.py`
- `make_fixed_test_subset.py`
- `evaluate_clean_consistent.py`
- `run_clean_recheck.py`
- `aggregate_clean_recheck.py`

Typical command:

```bash
python run_clean_recheck.py
python aggregate_clean_recheck.py
```

The formal clean result uses fixed subsets, restored checkpoint masks, `shuffle=False`, and per-utterance fast-state reset.

## Robustness Recheck

Core scripts:

- `evaluate_shd_robustness_consistent.py`
- `run_robustness_recheck.py`
- `aggregate_robustness_recheck.py`
- `run_robustness_only.sh`
- `run_all_robustness.sh`

Typical command for the current GPU workflow:

```bash
EVAL_DEVICE=cuda GPU_ID=0 bash run_robustness_only.sh
```

CPU evaluation is still supported:

```bash
EVAL_DEVICE=cpu bash run_robustness_only.sh
```

The formal robustness recheck covers spike-level noise (`drop`, `jitter`, `channel_dropout`, `insert_by_count`, `mixed`) and speed perturbation on the full 2264-sample SHD test subset.

## Formal Result Directories

Keep these directories in place:

- `results_shd/clean_recheck_v1/`
- `results_shd/clean_recheck_v1_summary/`
- `results_shd/robustness_recheck_v1/`
- `results_shd/robustness_recheck_v1_summary/`

Especially important files:

- `results_shd/clean_recheck_v1/train/`
- `results_shd/clean_recheck_v1/test_subset_500_seed0.json`
- `results_shd/clean_recheck_v1/test_subset_full.json`
- `results_shd/clean_recheck_v1/formal_run_inventory.csv`
- `results_shd/clean_recheck_v1_summary/clean_recheck_report.md`
- `results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md`

Do not delete checkpoints (`*.pth`) or config/mask metadata inside formal result directories.

## Archived Old Results

Old and intermediate results were moved to:

- `archive/experiments_before_clean_recheck_20260611/`
- `archive/scripts_before_clean_recheck_20260611/`
- `archive/cache_before_clean_recheck_20260611/`

Important archived historical directories:

- `archive/experiments_before_clean_recheck_20260611/formal_gpu_v1/`
- `archive/experiments_before_clean_recheck_20260611/robustness_v1/`
- `archive/experiments_before_clean_recheck_20260611/robustness_recheck_smoke_v1/`

## Directories Not For Formal Conclusions

The following archived directories are historical only:

- `results_shd/formal_gpu_v1/` was an early result set and did not preserve checkpoints. It is now archived as history.
- `results_shd/robustness_v1/` used an older robustness protocol and must not be cited as the current formal conclusion.
- Smoke, debug, temporary, and old result directories under `archive/experiments_before_clean_recheck_20260611/` are not current formal evidence.

## Current Conclusion Summary

The current robustness recheck conclusion is:

- Fastslow improves clean accuracy on the full SHD test subset.
- Robustness improvement is not proven under the tested distribution shifts.
- The final report states: fastslow has clean gain, but fastslow drops more in 16 of 22 perturbation conditions.

Primary report:

- `results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md`

