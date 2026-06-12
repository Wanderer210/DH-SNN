# Cleanup Plan

Date: 2026-06-11

This plan was generated before moving or deleting anything. The current formal experiment version is:

- `results_shd/clean_recheck_v1/`
- `results_shd/clean_recheck_v1_summary/`
- `results_shd/robustness_recheck_v1/`
- `results_shd/robustness_recheck_v1_summary/`

## Keep List

Core model and training code:

- `spike_dense_fastslow_shd.py`
- `main_dense_fastslow.py`
- `run_shd_experiments.py`
- `shd_dataset.py`
- `shd_generate_dataset.py`
- `main_dense_denri.py`

Clean recheck workflow:

- `inspect_formal_runs.py`
- `make_fixed_test_subset.py`
- `evaluate_clean_consistent.py`
- `run_clean_recheck.py`
- `aggregate_clean_recheck.py`

Robustness recheck workflow:

- `evaluate_shd_robustness_consistent.py`
- `run_robustness_recheck.py`
- `aggregate_robustness_recheck.py`
- `run_robustness_only.sh`
- `run_all_robustness.sh`

Additional files kept because they are required by current scripts or are documentation/checkpoints:

- `SNN_layers/`
- `dense_branch8_layer2_1ms_final_64neuron_MG_bs100_nl2h6_wocilpnorm_initzero_seed0_0.92105-srnn-shd.pth`
- `rnn_denri_branch2_1ms_final_64neuron_MG_bs100_nl2h6_woclipnorm_initzeros_seed0_0.91342-srnn-shd.pth`
- `BUG_REPORT.md`
- `FASTSLOW_SHD_REPORT.md`
- `readme.md`
- `results_shd/ROBUSTNESS_FINAL_REPORT.md`

Formal result directories kept in place:

- `results_shd/clean_recheck_v1/`
- `results_shd/clean_recheck_v1_summary/`
- `results_shd/robustness_recheck_v1/`
- `results_shd/robustness_recheck_v1_summary/`

Important formal artifacts kept in place:

- `results_shd/clean_recheck_v1/train/`
- `results_shd/clean_recheck_v1/test_subset_500_seed0.json`
- `results_shd/clean_recheck_v1/test_subset_full.json`
- `results_shd/clean_recheck_v1/formal_run_inventory.csv`
- `results_shd/clean_recheck_v1_summary/clean_recheck_report.md`
- `results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md`
- all `model_best.pth`, `model_final.pth`, `config.json`, `mask_info.json`, and mask checksum related files

## Archive List

Move these old/intermediate result directories to `archive/experiments_before_clean_recheck_20260611/`:

- `results_shd/_cpu_test/`
- `results_shd/_fixtest/`
- `results_shd/_gpu_test/`
- `results_shd/_sanity/`
- `results_shd/baseline/`
- `results_shd/code_smoke_gpu_v1/`
- `results_shd/demo/`
- `results_shd/exp/`
- `results_shd/formal_gpu_v1/`
- `results_shd/formal_gpu_v1_summary/`
- `results_shd/robustness_recheck_logs/`
- `results_shd/robustness_recheck_smoke_v1/`
- `results_shd/robustness_v1/`

Move these temporary/debug files to `archive/scripts_before_clean_recheck_20260611/`:

- `eval_simple.py`

Move these transient logs to `archive/cache_before_clean_recheck_20260611/`:

- `pipeline_robustness.log`

## Delete Cache List

Delete these cache directories/files after this plan is written:

- `__pycache__/`
- `SNN_layers/__pycache__/`
- all `*.pyc` inside those cache directories

## Review List

These files or directories are not moved automatically because their role may still matter for future comparisons or non-SHD variants:

- `aggregate_shd_results.py`
- `eval_robustness_all.py`
- `evaluate_shd_robustness.py`
- `inspect_robustness_checkpoints.py`
- `launch_final.sh`
- `launch_robustness.sh`
- `main_dense_origin.py`
- `main_rnn_denri.py`
- `main_rnn_origin.py`
- `run_formal_exp.sh`
- `run_full_pipeline.sh`
- `run_robustness_full.sh`
- `run_shd_robustness_experiments.py`
- `train_eval_one.py`

## Risks

- Some historical helper scripts may still be useful for reproducing older, non-formal results. They are marked `review` and left in place.
- `results_shd/robustness_v1/` contains an older, incorrect robustness protocol. It will be archived rather than deleted.
- `results_shd/formal_gpu_v1/` contains early logs and historical records. It will be archived rather than deleted.
- No checkpoint will be deleted. Checkpoints inside archived old results move with their parent directories.
- The current formal clean/robustness result directories will not be moved.

## Commands To Be Executed

```bash
mkdir -p archive/experiments_before_clean_recheck_20260611
mkdir -p archive/scripts_before_clean_recheck_20260611
mkdir -p archive/cache_before_clean_recheck_20260611

mv results_shd/_cpu_test archive/experiments_before_clean_recheck_20260611/
mv results_shd/_fixtest archive/experiments_before_clean_recheck_20260611/
mv results_shd/_gpu_test archive/experiments_before_clean_recheck_20260611/
mv results_shd/_sanity archive/experiments_before_clean_recheck_20260611/
mv results_shd/baseline archive/experiments_before_clean_recheck_20260611/
mv results_shd/code_smoke_gpu_v1 archive/experiments_before_clean_recheck_20260611/
mv results_shd/demo archive/experiments_before_clean_recheck_20260611/
mv results_shd/exp archive/experiments_before_clean_recheck_20260611/
mv results_shd/formal_gpu_v1 archive/experiments_before_clean_recheck_20260611/
mv results_shd/formal_gpu_v1_summary archive/experiments_before_clean_recheck_20260611/
mv results_shd/robustness_recheck_logs archive/experiments_before_clean_recheck_20260611/
mv results_shd/robustness_recheck_smoke_v1 archive/experiments_before_clean_recheck_20260611/
mv results_shd/robustness_v1 archive/experiments_before_clean_recheck_20260611/

mv eval_simple.py archive/scripts_before_clean_recheck_20260611/
mv pipeline_robustness.log archive/cache_before_clean_recheck_20260611/

rm -rf __pycache__ SNN_layers/__pycache__
```

## Additional Code Cleanup Plan

Requested after the first cleanup pass. These scripts are legacy/intermediate workflow code and are not required by the current clean recheck or robustness recheck workflow:

- `aggregate_shd_results.py`: aggregator for archived `formal_gpu_v1/`
- `eval_robustness_all.py`: older robustness protocol runner for archived `robustness_v1/`
- `evaluate_shd_robustness.py`: older robustness implementation superseded by `evaluate_shd_robustness_consistent.py`
- `launch_final.sh`: old robustness launcher using archived/legacy scripts
- `launch_robustness.sh`: old robustness launcher for archived `robustness_v1/`
- `run_formal_exp.sh`: old formal GPU launcher for archived `formal_gpu_v1/`
- `run_full_pipeline.sh`: old monolithic pipeline superseded by explicit recheck scripts and wrappers
- `run_robustness_full.sh`: old robustness full launcher for archived `robustness_v1/`
- `run_shd_robustness_experiments.py`: old batch runner using `evaluate_shd_robustness.py`
- `train_eval_one.py`: old one-off training/eval helper depending on archived `eval_simple.py`

These files will be moved to `archive/scripts_before_clean_recheck_20260611/`.

Files explicitly kept after dependency check:

- `inspect_robustness_checkpoints.py`: used by current `run_all_robustness.sh`
- `main_dense_origin.py`: original SFNN baseline code
- `main_rnn_denri.py`: original DH-SRNN code
- `main_rnn_origin.py`: original SRNN baseline code

