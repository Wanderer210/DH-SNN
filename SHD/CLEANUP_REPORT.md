# Cleanup Report

Cleanup time: 2026-06-11

Working directory: `/home/zy/zhaoyue/DH-SNN-main/SHD`

## Generated Cleanup Files

- `cleanup_inventory.csv`: pre-cleanup inventory, 849 rows
- `cleanup_plan.md`: cleanup plan written before any move/delete action
- `cleanup_manifest_after.csv`: post-cleanup manifest, 848 rows
- `README_EXPERIMENTS.md`: current experiment layout and formal-result guide
- `.gitignore`: local ignore rules for cache, large data, checkpoints, and large per-sample outputs

## Kept Core Code

Core model and training files kept in place:

- `spike_dense_fastslow_shd.py`
- `main_dense_fastslow.py`
- `run_shd_experiments.py`
- `shd_dataset.py`
- `shd_generate_dataset.py`
- `main_dense_denri.py`

Clean recheck workflow kept in place:

- `inspect_formal_runs.py`
- `make_fixed_test_subset.py`
- `evaluate_clean_consistent.py`
- `run_clean_recheck.py`
- `aggregate_clean_recheck.py`

Robustness recheck workflow kept in place:

- `evaluate_shd_robustness_consistent.py`
- `run_robustness_recheck.py`
- `aggregate_robustness_recheck.py`
- `run_robustness_only.sh`
- `run_all_robustness.sh`

`run_robustness_only.sh` and `run_all_robustness.sh` were kept because they are current wrapper scripts for the formal robustness pipeline.

## Kept Formal Results

The current formal result directories were kept in place:

- `results_shd/clean_recheck_v1/`
- `results_shd/clean_recheck_v1_summary/`
- `results_shd/robustness_recheck_v1/`
- `results_shd/robustness_recheck_v1_summary/`

Important formal artifacts were kept:

- `results_shd/clean_recheck_v1/train/`
- `results_shd/clean_recheck_v1/test_subset_500_seed0.json`
- `results_shd/clean_recheck_v1/test_subset_full.json`
- `results_shd/clean_recheck_v1/formal_run_inventory.csv`
- `results_shd/clean_recheck_v1_summary/clean_recheck_report.md`
- `results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md`

All checkpoints were preserved. Post-cleanup checkpoint count under `SHD/`: 7 `*.pth` files.

## Archived Old Result Directories

Moved to `archive/experiments_before_clean_recheck_20260611/`:

- `_cpu_test/`
- `_fixtest/`
- `_gpu_test/`
- `_sanity/`
- `baseline/`
- `code_smoke_gpu_v1/`
- `demo/`
- `exp/`
- `formal_gpu_v1/`
- `formal_gpu_v1_summary/`
- `robustness_recheck_logs/`
- `robustness_recheck_smoke_v1/`
- `robustness_v1/`

Notes:

- `formal_gpu_v1/` is historical only. It does not define the current formal conclusion.
- `robustness_v1/` used the older robustness protocol and must not be cited as the current robustness conclusion.
- Reports and checkpoints inside archived directories were moved with their parent directories, not deleted.

## Archived Temporary Scripts And Logs

Moved to `archive/scripts_before_clean_recheck_20260611/`:

- `aggregate_shd_results.py`
- `eval_robustness_all.py`
- `eval_simple.py`
- `evaluate_shd_robustness.py`
- `launch_final.sh`
- `launch_robustness.sh`
- `run_formal_exp.sh`
- `run_full_pipeline.sh`
- `run_robustness_full.sh`
- `run_shd_robustness_experiments.py`
- `train_eval_one.py`

These files were old or intermediate workflow scripts superseded by the current clean/robustness recheck pipeline.

Moved to `archive/cache_before_clean_recheck_20260611/`:

- `pipeline_robustness.log`

## Deleted Cache Files

Deleted cache directories:

- `__pycache__/`
- `SNN_layers/__pycache__/`

Deleted compiled cache files previously inside those directories:

- `aggregate_robustness_recheck.cpython-39.pyc`
- `eval_simple.cpython-39.pyc`
- `evaluate_shd_robustness.cpython-39.pyc`
- `evaluate_shd_robustness_consistent.cpython-39.pyc`
- `main_dense_fastslow.cpython-39.pyc`
- `run_robustness_recheck.cpython-39.pyc`
- `spike_dense_fastslow_shd.cpython-39.pyc`
- `spike_dense.cpython-39.pyc`
- `spike_neuron.cpython-39.pyc`

No `.csv`, `.md`, `.json`, or `.pth` file was deleted.

## Review Items Left In Place

These files were not moved because they are either original baseline/RNN code or are still referenced by the current wrapper scripts:

- `inspect_robustness_checkpoints.py`
- `main_dense_origin.py`
- `main_rnn_denri.py`
- `main_rnn_origin.py`

## Cleaned Directory Structure

Top-level directory structure after cleanup:

```text
.
./SNN_layers
./archive
./archive/cache_before_clean_recheck_20260611
./archive/experiments_before_clean_recheck_20260611
./archive/scripts_before_clean_recheck_20260611
./results_shd
./results_shd/clean_recheck_v1
./results_shd/clean_recheck_v1_summary
./results_shd/robustness_recheck_v1
./results_shd/robustness_recheck_v1_summary
```

## Validation Results

Core-file existence checks passed:

- `spike_dense_fastslow_shd.py`
- `main_dense_fastslow.py`
- `evaluate_clean_consistent.py`
- `run_clean_recheck.py`
- `evaluate_shd_robustness_consistent.py`
- `run_robustness_recheck.py`
- `aggregate_robustness_recheck.py`

Formal result directory checks passed:

- `results_shd/clean_recheck_v1/`
- `results_shd/clean_recheck_v1/train/`
- `results_shd/robustness_recheck_v1/`
- `results_shd/robustness_recheck_v1_summary/`

Help-command validation passed:

```bash
/home/zy/miniconda3/envs/dhsnn/bin/python run_clean_recheck.py --help
/home/zy/miniconda3/envs/dhsnn/bin/python run_robustness_recheck.py --help
/home/zy/miniconda3/envs/dhsnn/bin/python aggregate_clean_recheck.py --help
/home/zy/miniconda3/envs/dhsnn/bin/python aggregate_robustness_recheck.py --help
```

Additional lightweight validation after code cleanup passed:

```bash
/home/zy/miniconda3/envs/dhsnn/bin/python -m py_compile spike_dense_fastslow_shd.py main_dense_fastslow.py evaluate_clean_consistent.py run_clean_recheck.py evaluate_shd_robustness_consistent.py run_robustness_recheck.py aggregate_robustness_recheck.py inspect_robustness_checkpoints.py
bash -n run_all_robustness.sh
bash -n run_robustness_only.sh
```

No full clean or robustness experiment was rerun during cleanup validation.

## Current Formal Conclusion Reminder

The current formal conclusion is from `results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md`:

- Fastslow improves clean accuracy.
- Robustness gain is not proven.
- Fastslow drops more in 16 of 22 perturbation conditions.

## Follow-Up Suggestions

- Use `README_EXPERIMENTS.md` as the entry point for future experiment runs.
- Treat archived `formal_gpu_v1/` and `robustness_v1/` as historical records only.
- Review the files listed in "Review Items Left In Place" before deciding whether to archive more helper scripts.
