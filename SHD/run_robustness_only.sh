#!/bin/bash
# ============================================================================
# SHD Robustness Recheck Pipeline (no retraining needed)
# Usage: nohup bash run_robustness_only.sh > pipeline_robustness.log 2>&1 &
# ============================================================================
set -Eeuo pipefail
cd /home/zy/zhaoyue/DH-SNN-main/SHD

PYTHON=/home/zy/miniconda3/envs/dhsnn/bin/python
TEST_DIR=~/zhaoyue/DH-SNN-main/data/SHD/test_1ms
EVAL_DEVICE=${EVAL_DEVICE:-cuda}
GPU_ID=${GPU_ID:-0}

log() { echo "[$(date '+%H:%M:%S')] $*"; }
trap 'rc=$?; log "ERROR: command failed at line $LINENO with exit code $rc"; exit $rc' ERR

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

clean_acc_from_csv() {
    awk -F, 'NR==2 {print $10}' "$1"
}

log "============================================"
log "SHD Robustness Pipeline: $(date)"
log "Eval device: ${EVAL_DEVICE} gpu_id=${GPU_ID}"
log "============================================"

# ---- Step 0: Verify checkpoints ----
log "STEP 0: Verify checkpoints"
$PYTHON -c "
import torch, hashlib
for mode, path in [('baseline', 'results_shd/clean_recheck_v1/train/baseline_slow_only/seed0/model_best.pth'),
                     ('fastslow', 'results_shd/clean_recheck_v1/train/fastslow_default/seed0/model_best.pth')]:
    s = torch.load(path, map_location='cpu', weights_only=True)
    has_mask = 'dense_1.mask' in s
    md5 = hashlib.md5(s['dense_1.mask'].cpu().numpy().tobytes()).hexdigest()[:12] if has_mask else 'NONE'
    print(f'{mode}: mask_in_ckpt={has_mask} md5={md5}')
print('All checkpoints OK')
"

# ---- Step 1: Clean eval (full set, CPU) ----
log "STEP 1: Clean Eval (full 2264, ${EVAL_DEVICE})"
mkdir -p results_shd/clean_recheck_v1/full_cpu

SUBSET_FULL=results_shd/clean_recheck_v1/test_subset_full.json

BL_CSV=results_shd/clean_recheck_v1/full_cpu/baseline_slow_only/clean_result.csv
if [ -s "$BL_CSV" ]; then
    log "  baseline clean exists, reusing $BL_CSV"
else
    $PYTHON evaluate_clean_consistent.py \
        --checkpoint_dir results_shd/clean_recheck_v1/train/baseline_slow_only/seed0 \
        --mode baseline_slow_only --seed 0 --test_dir "$TEST_DIR" \
        --subset_json "$SUBSET_FULL" \
        --save_dir results_shd/clean_recheck_v1/full_cpu/baseline_slow_only \
        --device "$EVAL_DEVICE" --gpu_id "$GPU_ID" --batch_size 32 --reset_fast_state per_utterance
fi
BL_ACC=$(clean_acc_from_csv "$BL_CSV")
log "  baseline clean: $BL_ACC"

FS_CSV=results_shd/clean_recheck_v1/full_cpu/fastslow_default/clean_result.csv
if [ -s "$FS_CSV" ]; then
    log "  fastslow clean exists, reusing $FS_CSV"
else
    $PYTHON evaluate_clean_consistent.py \
        --checkpoint_dir results_shd/clean_recheck_v1/train/fastslow_default/seed0 \
        --mode fastslow_default --seed 0 --test_dir "$TEST_DIR" \
        --subset_json "$SUBSET_FULL" \
        --save_dir results_shd/clean_recheck_v1/full_cpu/fastslow_default \
        --device "$EVAL_DEVICE" --gpu_id "$GPU_ID" --batch_size 32 --reset_fast_state per_utterance
fi
FS_ACC=$(clean_acc_from_csv "$FS_CSV")
log "  fastslow clean: $FS_ACC"
log "  Delta: $($PYTHON -c "print($FS_ACC - $BL_ACC)")"

# ---- Step 2: Smoke test (500-subset, quick check) ----
log "STEP 2: Smoke Test (500-subset, ${EVAL_DEVICE})"
SUBSET_500=results_shd/clean_recheck_v1/test_subset_500_seed0.json

$PYTHON run_robustness_recheck.py \
    --checkpoint_root results_shd/clean_recheck_v1/train \
    --save_root results_shd/robustness_recheck_smoke_v1 \
    --test_dir "$TEST_DIR" \
    --subset_json "$SUBSET_500" \
    --modes baseline_slow_only fastslow_default --seeds 0 \
    --device "$EVAL_DEVICE" --gpu_id "$GPU_ID" --batch_size 32 --experiments clean noise speed \
    --noise_types drop jitter channel_dropout insert_by_count mixed \
    --drop_probs 0.10 \
    --jitter_bins_list 2 \
    --channel_dropout_probs 0.10 \
    --insert_ratios 0.20 \
    --speed_factors 0.85 1.00 1.15 \
    --skip_completed 1 \
    --timeout_seconds 1800
log "Smoke test DONE"

# Quick sanity
log "Smoke sanity check:"
$PYTHON -c "
import csv, glob
for f in sorted(glob.glob('results_shd/robustness_recheck_smoke_v1/**/robustness_result.csv', recursive=True)):
    with open(f) as fh:
        for row in csv.DictReader(fh):
            if row['perturbation'] == 'clean':
                print(f'  {row[\"mode\"]}: clean_acc={row[\"test_acc\"]}')
"

# ---- Step 3: Formal robustness (full 2264, CPU) ----
log "STEP 3: Formal Robustness (full 2264, ${EVAL_DEVICE}) — ~2-3 hours"

$PYTHON run_robustness_recheck.py \
    --checkpoint_root results_shd/clean_recheck_v1/train \
    --save_root results_shd/robustness_recheck_v1 \
    --test_dir "$TEST_DIR" \
    --subset_json "$SUBSET_FULL" \
    --modes baseline_slow_only fastslow_default --seeds 0 \
    --device "$EVAL_DEVICE" --gpu_id "$GPU_ID" --batch_size 32 --experiments clean noise speed \
    --noise_types drop jitter channel_dropout insert_by_count mixed \
    --drop_probs 0.05 0.10 0.20 0.30 \
    --jitter_bins_list 1 2 5 10 \
    --channel_dropout_probs 0.05 0.10 0.20 0.30 \
    --insert_ratios 0.10 0.20 0.50 1.00 \
    --speed_factors 0.70 0.85 1.00 1.15 1.30 \
    --skip_completed 1 \
    --timeout_seconds 7200
log "Formal robustness DONE"

# ---- Step 4: Aggregate ----
log "STEP 4: Aggregate"
$PYTHON aggregate_robustness_recheck.py \
    --save_root results_shd/robustness_recheck_v1 \
    --out_dir results_shd/robustness_recheck_v1_summary
log "Aggregation DONE"

# ---- Step 5: Report ----
log "STEP 5: Generate Report"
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

eval_device = os.environ.get('EVAL_DEVICE', 'cuda')

def noise_level_value(row):
    for key in ('drop_prob', 'jitter_bins', 'channel_dropout_prob', 'insert_ratio'):
        value = row.get(key, '')
        if value != '':
            return sf(value)
    return 0.0

clean = [r for r in results if r['perturbation'] == 'clean']
noise = [r for r in results if r['perturbation'] == 'noise']
speed = [r for r in results if r['perturbation'] == 'speed']

bl_c = [r for r in clean if 'baseline' in r['mode']]
fs_c = [r for r in clean if 'fastslow' in r['mode']]
bl_acc = sf(bl_c[0]['test_acc']) if bl_c else 0
fs_acc = sf(fs_c[0]['test_acc']) if fs_c else 0

R = []
R.append('# SHD Robustness Recheck Report')
R.append(''); R.append(f'**Date**: {datetime.datetime.now().strftime(\"%Y-%m-%d %H:%M\")}')
R.append('**Checkpoints**: clean_recheck_v1/train (mask=checkpoint_buffer)')
R.append(f'**Test set**: full 2264 samples | **Device**: {eval_device} eval | **Seed**: 0')
R.append('')
R.append('## 1. Clean Accuracy')
R.append(f'| baseline | fastslow | Gain |'); R.append(f'|:---:|:---:|:---:|')
R.append(f'| {bl_acc:.4f} | {fs_acc:.4f} | {fs_acc-bl_acc:+.4f} |')
R.append('')

R.append('## 2. Noise Robustness')
R.append('| Mode | Type | Level | Acc | Drop |'); R.append('|------|------|-------|:---:|:----:|')
for r in sorted(noise, key=lambda x: (x['mode'], x['noise_type'], noise_level_value(x))):
    nt=r['noise_type']; lv=''
    if nt=='drop': lv=r.get('drop_prob','')
    elif nt=='jitter': lv=r.get('jitter_bins','')
    elif nt=='channel_dropout': lv=r.get('channel_dropout_prob','')
    elif nt=='insert_by_count': lv=r.get('insert_ratio','')
    elif nt=='mixed': lv='mixed'
    R.append(f'| {r[\"mode\"]} | {nt} | {lv} | {r[\"test_acc\"]} | {r[\"acc_drop\"]} |')
R.append('')

R.append('## 3. Speed Robustness')
R.append('| Mode | Factor | Acc | Drop |'); R.append('|------|:------:|:---:|:----:|')
for r in sorted(speed, key=lambda x: (x['mode'], sf(x['speed_factor']))):
    R.append(f'| {r[\"mode\"]} | {r[\"speed_factor\"]} | {r[\"test_acc\"]} | {r[\"acc_drop\"]} |')
R.append('')

R.append('## 4. Pairwise Comparison')
R.append('| Condition | BL Acc | FS Acc | Gain | BL Drop | FS Drop | ΔDrop | Verdict |')
R.append('|-----------|:------:|:------:|:----:|:-------:|:-------:|:-----:|---------|')

pairs = []
pairs.append(('clean', bl_acc, fs_acc, 0.0, 0.0))
grp = defaultdict(dict)
for r in noise:
    nt=r['noise_type']; lv=''
    if nt=='drop': lv=r.get('drop_prob','')
    elif nt=='jitter': lv=r.get('jitter_bins','')
    elif nt=='channel_dropout': lv=r.get('channel_dropout_prob','')
    elif nt=='insert_by_count': lv=r.get('insert_ratio','')
    elif nt=='mixed': lv='mixed'
    grp[f'{nt}_{lv}'][r['mode']]=r
for k,g in sorted(grp.items()):
    if 'baseline_slow_only' in g and 'fastslow_default' in g:
        bl=g['baseline_slow_only']; fs=g['fastslow_default']
        pairs.append((k, sf(bl['test_acc']), sf(fs['test_acc']), sf(bl['acc_drop']), sf(fs['acc_drop'])))
grp2=defaultdict(dict)
for r in speed: grp2[r['speed_factor']][r['mode']]=r
for k,g in sorted(grp2.items()):
    if k!='1.0' and 'baseline_slow_only' in g and 'fastslow_default' in g:
        bl=g['baseline_slow_only']; fs=g['fastslow_default']
        pairs.append((f'speed_{k}', sf(bl['test_acc']), sf(fs['test_acc']), sf(bl['acc_drop']), sf(fs['acc_drop'])))

more_robust=0; less_robust=0
for cond,bla,fsa,bld,fsd in pairs:
    gain=fsa-bla; dd=fsd-bld
    if dd<=0.001: more_robust+=1
    else: less_robust+=1
    v=''
    if gain>0.001 and dd<=0.001: v='✅ more accurate & robust'
    elif gain>0.001 and dd>0.001: v='⚠️ more accurate, less robust'
    elif gain<=0.001 and dd<=0.001: v='➖ no advantage'
    else: v='❌ worse'
    R.append(f'| {cond} | {bla:.4f} | {fsa:.4f} | {gain:+.4f} | {bld:.4f} | {fsd:.4f} | {dd:+.4f} | {v} |')

R.append(''); R.append('## 5. Conclusion'); R.append('')
total_cond = more_robust+less_robust
if fs_acc>bl_acc and more_robust>less_robust:
    R.append(f'**Conclusion A**: Fastslow is more accurate AND more robust ({more_robust}/{total_cond} conditions).')
elif fs_acc>bl_acc:
    R.append(f'**Conclusion B**: Fastslow has clean gain ({fs_acc-bl_acc:+.4f}) but robustness gain NOT proven.')
    R.append(f'Fastslow drops more in {less_robust}/{total_cond} perturbation conditions.')
else:
    R.append('**Conclusion C**: No clear advantage.')
R.append(''); R.append('---'); R.append('*Generated by run_robustness_only.sh*')

os.makedirs('results_shd/robustness_recheck_v1_summary', exist_ok=True)
with open('results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md','w') as f:
    f.write('\n'.join(R))
print('Report saved')
"

log "============================================"
log "Pipeline Complete: $(date)"
log "Report: results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md"
log "============================================"
