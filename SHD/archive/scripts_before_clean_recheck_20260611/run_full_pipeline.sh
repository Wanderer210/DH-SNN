#!/bin/bash
# ============================================================================
# Full SHD Fast-Slow Pipeline: Train → Clean Eval → Robustness → Report
# Usage: nohup bash run_full_pipeline.sh > pipeline.log 2>&1 &
# Survives SSH disconnect.
# ============================================================================
set -e
cd /home/zy/zhaoyue/DH-SNN-main/SHD

PYTHON=/home/zy/miniconda3/envs/dhsnn/bin/python
TRAIN_DIR=~/zhaoyue/DH-SNN-main/data/SHD/train_1ms
TEST_DIR=~/zhaoyue/DH-SNN-main/data/SHD/test_1ms
DATE=$(date +%Y%m%d_%H%M%S)

log() { echo "[$(date '+%H:%M:%S')] $*"; }

log "============================================"
log "SHD Full Pipeline Started: $(date)"
log "============================================"

# ---- Step 0: Create directories & test subsets ----
log "STEP 0: Setup"
mkdir -p results_shd/clean_recheck_v1/train/{baseline_slow_only,fastslow_default}/seed0
mkdir -p results_shd/clean_recheck_v1
mkdir -p results_shd/robustness_recheck_v1
mkdir -p results_shd/robustness_recheck_v1_summary

$PYTHON make_fixed_test_subset.py --test_dir "$TEST_DIR" --subset_size 500 --seed 0 \
    --out_json results_shd/clean_recheck_v1/test_subset_500_seed0.json
$PYTHON make_fixed_test_subset.py --test_dir "$TEST_DIR" --subset_size -1 --seed 0 \
    --out_json results_shd/clean_recheck_v1/test_subset_full.json
log "Subsets created"

# ---- Step 1: Train baseline (GPU 0) ----
log "STEP 1: Train baseline_slow_only"
$PYTHON main_dense_fastslow.py \
    --epochs 20 --lr 0.01 --batch_size 32 --seed 0 --branch 4 \
    --device cuda --gpu_id 0 --deterministic 1 \
    --train_dir "$TRAIN_DIR" --test_dir "$TEST_DIR" \
    --eval_subset 500 --use_fast_weights 0 \
    --gamma_fw 0.1 --eta_fw 0.001 --mask_type random \
    --save_dir results_shd/clean_recheck_v1/train/baseline_slow_only/seed0 \
    --log_fast_diag 0 --log_gpu_memory 0 --diag_interval 5
log "baseline_slow_only DONE"

# ---- Step 2: Train fastslow (GPU 0) ----
log "STEP 2: Train fastslow_default"
$PYTHON main_dense_fastslow.py \
    --epochs 20 --lr 0.01 --batch_size 32 --seed 0 --branch 4 \
    --device cuda --gpu_id 0 --deterministic 1 \
    --train_dir "$TRAIN_DIR" --test_dir "$TEST_DIR" \
    --eval_subset 500 --use_fast_weights 1 \
    --gamma_fw 0.1 --eta_fw 0.001 --mask_type random \
    --save_dir results_shd/clean_recheck_v1/train/fastslow_default/seed0 \
    --log_fast_diag 0 --log_gpu_memory 0 --diag_interval 5
log "fastslow_default DONE"

# ---- Step 3: Clean recheck (CPU) ----
log "STEP 3: Clean Recheck"
$PYTHON evaluate_clean_consistent.py \
    --checkpoint_dir results_shd/clean_recheck_v1/train/baseline_slow_only/seed0 \
    --mode baseline_slow_only --seed 0 --test_dir "$TEST_DIR" \
    --subset_json results_shd/clean_recheck_v1/test_subset_full.json \
    --save_dir results_shd/clean_recheck_v1/full_cpu/baseline_slow_only \
    --device cpu --batch_size 32 --reset_fast_state per_utterance
log "  baseline clean: $(head -2 results_shd/clean_recheck_v1/full_cpu/baseline_slow_only/clean_result.csv | tail -1 | awk -F, '{print $10}')"

$PYTHON evaluate_clean_consistent.py \
    --checkpoint_dir results_shd/clean_recheck_v1/train/fastslow_default/seed0 \
    --mode fastslow_default --seed 0 --test_dir "$TEST_DIR" \
    --subset_json results_shd/clean_recheck_v1/test_subset_full.json \
    --save_dir results_shd/clean_recheck_v1/full_cpu/fastslow_default \
    --device cpu --batch_size 32 --reset_fast_state per_utterance
log "  fastslow clean: $(head -2 results_shd/clean_recheck_v1/full_cpu/fastslow_default/clean_result.csv | tail -1 | awk -F, '{print $10}')"
log "Clean recheck DONE"

# ---- Step 4: Robustness (full 2264, CPU) ----
log "STEP 4: Robustness Recheck (this takes ~2-3 hours)"
$PYTHON run_robustness_recheck.py \
    --checkpoint_root results_shd/clean_recheck_v1/train \
    --save_root results_shd/robustness_recheck_v1 \
    --test_dir "$TEST_DIR" \
    --subset_json results_shd/clean_recheck_v1/test_subset_full.json \
    --modes baseline_slow_only fastslow_default --seeds 0 \
    --device cpu --batch_size 32 --experiments clean noise speed \
    --noise_types drop jitter channel_dropout insert_by_count mixed \
    --drop_probs 0.05 0.10 0.20 0.30 \
    --jitter_bins_list 1 2 5 10 \
    --channel_dropout_probs 0.05 0.10 0.20 0.30 \
    --insert_ratios 0.10 0.20 0.50 1.00 \
    --speed_factors 0.70 0.85 1.00 1.15 1.30
log "Robustness recheck DONE"

# ---- Step 5: Aggregate ----
log "STEP 5: Aggregate & Report"
$PYTHON aggregate_robustness_recheck.py \
    --save_root results_shd/robustness_recheck_v1 \
    --out_dir results_shd/robustness_recheck_v1_summary

# ---- Step 6: Generate report ----
log "STEP 6: Generate Final Report"
$PYTHON -c "
import csv, glob, os, datetime
from collections import defaultdict

def sf(v, d=0.0):
    try: return float(v)
    except: return d

results = []
for f in sorted(glob.glob('results_shd/robustness_recheck_v1/**/robustness_result.csv', recursive=True)):
    with open(f) as fh:
        for row in csv.DictReader(fh):
            results.append(row)

clean = [r for r in results if r['perturbation'] == 'clean']
noise = [r for r in results if r['perturbation'] == 'noise']
speed = [r for r in results if r['perturbation'] == 'speed']

bl_clean = [r for r in clean if 'baseline' in r['mode']]
fs_clean = [r for r in clean if 'fastslow' in r['mode']]
bl_acc = sf(bl_clean[0]['test_acc']) if bl_clean else 0
fs_acc = sf(fs_clean[0]['test_acc']) if fs_clean else 0

lines = []
lines.append('# SHD Robustness Recheck Report')
lines.append('')
lines.append(f'**Date**: {datetime.datetime.now().strftime(\"%Y-%m-%d %H:%M\")}')
lines.append(f'**Checkpoints**: results_shd/clean_recheck_v1/train')
lines.append(f'**Mask source**: checkpoint_buffer (all)')
lines.append(f'**Test set**: full 2264 samples')
lines.append(f'**Device**: CPU (eval), GPU (train)')
lines.append(f'**Seed**: 0 (preliminary)')
lines.append('')
lines.append('## 1. Clean Accuracy')
lines.append('')
lines.append(f'| Mode | Acc |')
lines.append(f'|------|:---:|')
lines.append(f'| baseline_slow_only | {bl_acc:.4f} |')
lines.append(f'| fastslow_default | {fs_acc:.4f} |')
lines.append(f'| **Fastslow Gain** | **{fs_acc-bl_acc:+.4f}** |')
lines.append('')

lines.append('## 2. Noise Robustness')
lines.append('')
header = '| Mode | Noise | Level | Acc | Drop |'
sep    = '|------|-------|-------|:---:|:----:|'
lines.append(header); lines.append(sep)
for r in sorted(noise, key=lambda x: (x['mode'], x['noise_type'], sf(x.get('drop_prob', x.get('jitter_bins', x.get('channel_dropout_prob', x.get('insert_ratio', '0'))))))):
    nt = r['noise_type']
    lv = ''
    if nt == 'drop': lv = r.get('drop_prob','')
    elif nt == 'jitter': lv = r.get('jitter_bins','')
    elif nt == 'channel_dropout': lv = r.get('channel_dropout_prob','')
    elif nt == 'insert_by_count': lv = r.get('insert_ratio','')
    elif nt == 'mixed': lv = 'mixed'
    lines.append(f'| {r[\"mode\"]} | {nt} | {lv} | {r[\"test_acc\"]} | {r[\"acc_drop\"]} |')
lines.append('')

lines.append('## 3. Speed Robustness')
lines.append('')
lines.append('| Mode | Speed | Acc | Drop |')
lines.append('|------|:-----:|:---:|:----:|')
for r in sorted(speed, key=lambda x: (x['mode'], sf(x['speed_factor']))):
    lines.append(f'| {r[\"mode\"]} | {r[\"speed_factor\"]} | {r[\"test_acc\"]} | {r[\"acc_drop\"]} |')
lines.append('')

lines.append('## 4. Pairwise Comparison')
lines.append('')
lines.append('| Condition | BL Acc | FS Acc | Gain | BL Drop | FS Drop | ΔDrop | Verdict |')
lines.append('|-----------|:------:|:------:|:----:|:-------:|:-------:|:-----:|---------|')

# Build pairwise
pairs = []
pairs.append(('clean', bl_acc, fs_acc, 0.0, 0.0))

groups = defaultdict(dict)
for r in noise:
    nt = r['noise_type']; lv = ''
    if nt == 'drop': lv = r.get('drop_prob','')
    elif nt == 'jitter': lv = r.get('jitter_bins','')
    elif nt == 'channel_dropout': lv = r.get('channel_dropout_prob','')
    elif nt == 'insert_by_count': lv = r.get('insert_ratio','')
    elif nt == 'mixed': lv = 'mixed'
    k = f'{nt}_{lv}'
    groups[k][r['mode']] = r

for k, g in sorted(groups.items()):
    if 'baseline_slow_only' in g and 'fastslow_default' in g:
        bl = g['baseline_slow_only']; fs = g['fastslow_default']
        pairs.append((k, sf(bl['test_acc']), sf(fs['test_acc']), sf(bl['acc_drop']), sf(fs['acc_drop'])))

groups2 = defaultdict(dict)
for r in speed:
    groups2[r['speed_factor']][r['mode']] = r

for sf_key, g in sorted(groups2.items()):
    if sf_key != '1.0' and 'baseline_slow_only' in g and 'fastslow_default' in g:
        bl = g['baseline_slow_only']; fs = g['fastslow_default']
        pairs.append((f'speed_{sf_key}', sf(bl['test_acc']), sf(fs['test_acc']), sf(bl['acc_drop']), sf(fs['acc_drop'])))

for cond, bla, fsa, bld, fsd in pairs:
    gain = fsa - bla; dd = fsd - bld
    v = ''
    if gain > 0.001 and dd <= 0.001: v = '✅ more accurate & robust'
    elif gain > 0.001 and dd > 0.001: v = '⚠️ more accurate, less robust'
    elif gain <= 0.001 and dd <= 0.001: v = '➖ no advantage'
    else: v = '❌ worse'
    lines.append(f'| {cond} | {bla:.4f} | {fsa:.4f} | {gain:+.4f} | {bld:.4f} | {fsd:.4f} | {dd:+.4f} | {v} |')

lines.append('')
lines.append('## 5. Conclusion')
lines.append('')

# Count verdicts
gains = [fsa - bla for _, bla, fsa, _, _ in pairs if _ > 0]
drops = [fsd - bld for _, _, _, bld, fsd in pairs if _ > 0]
more_robust = sum(1 for d in drops if d <= 0.001)
less_robust = sum(1 for d in drops if d > 0.001)

if fs_acc > bl_acc and more_robust > less_robust:
    lines.append('**Conclusion A**: Fastslow is both more accurate AND more robust than baseline under most perturbations.')
elif fs_acc > bl_acc:
    lines.append(f'**Conclusion B**: Fastslow has clean accuracy gain ({fs_acc-bl_acc:+.4f}), but robustness gain is NOT proven.')
    lines.append(f'Fastslow drops more in {less_robust}/{len(drops)} perturbation conditions.')
else:
    lines.append('**Conclusion C**: Fastslow shows no clear advantage over baseline.')

lines.append('')
lines.append('---')
lines.append('*Generated by run_full_pipeline.sh*')

with open('results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md', 'w') as f:
    f.write('\n'.join(lines))
print('Report saved')
"

log "============================================"
log "Pipeline Complete: $(date)"
log "Report: results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md"
log "============================================"
