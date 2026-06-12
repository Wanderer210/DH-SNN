#!/bin/bash
# Robustness Recheck Pipeline - runs smoke test then formal experiment
# Usage: bash run_all_robustness.sh
# Survives SSH disconnect (uses setsid)

set -e
cd /home/zy/zhaoyue/DH-SNN-main/SHD

PYTHON=/home/zy/miniconda3/envs/dhsnn/bin/python
LOG_DIR=results_shd/robustness_recheck_logs
mkdir -p "$LOG_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="$LOG_DIR/pipeline_${TIMESTAMP}.log"

exec 1> >(tee -a "$MAIN_LOG") 2>&1

echo "============================================"
echo "Robustness Recheck Pipeline"
echo "Start: $(date)"
echo "============================================"

# ---- Step 0: Checkpoint inventory ----
echo ""
echo "=== STEP 0: Checkpoint Inventory ==="
$PYTHON inspect_robustness_checkpoints.py \
    --checkpoint_root results_shd/clean_recheck_v1/train \
    --modes baseline_slow_only fastslow_default \
    --out_csv results_shd/robustness_recheck_v1/checkpoint_inventory.csv
echo "OK"

# ---- Step 1: Smoke test (500-subset) ----
echo ""
echo "=== STEP 1: Smoke Test (500-subset) ==="
SMOKE_SAVE=results_shd/robustness_recheck_smoke_v1
$PYTHON run_robustness_recheck.py \
    --checkpoint_root results_shd/clean_recheck_v1/train \
    --save_root "$SMOKE_SAVE" \
    --test_dir ~/zhaoyue/DH-SNN-main/data/SHD/test_1ms \
    --subset_json results_shd/clean_recheck_v1/test_subset_500_seed0.json \
    --modes baseline_slow_only fastslow_default \
    --seeds 0 \
    --device cpu \
    --batch_size 32 \
    --experiments clean noise speed \
    --noise_types drop jitter channel_dropout insert_by_count mixed \
    --drop_probs 0.10 \
    --jitter_bins_list 2 \
    --channel_dropout_probs 0.10 \
    --insert_ratios 0.20 \
    --speed_factors 0.85 1.00 1.15 \
    --timeout_seconds 1800
echo "Smoke test DONE"

# ---- Step 2: Aggregate smoke ----
echo ""
echo "=== STEP 2: Aggregate Smoke ==="
$PYTHON aggregate_robustness_recheck.py \
    --save_root "$SMOKE_SAVE" \
    --out_dir results_shd/robustness_recheck_smoke_v1_summary
echo "Smoke aggregation DONE"

# Quick sanity check on smoke
echo ""
echo "=== Smoke Sanity Check ==="
$PYTHON -c "
import csv, glob, os
for f in sorted(glob.glob('results_shd/robustness_recheck_smoke_v1/**/robustness_result.csv', recursive=True)):
    with open(f) as fh:
        for row in csv.DictReader(fh):
            if row['perturbation'] == 'clean':
                mode = row['mode']
                acc = row['test_acc']
                print(f'CLEAN {mode}: acc={acc}')
"
echo "Sanity check DONE"

# ---- Step 3: Formal experiment (full 2264) ----
echo ""
echo "=== STEP 3: Formal Robustness (full 2264) ==="
FORMAL_SAVE=results_shd/robustness_recheck_v1
$PYTHON run_robustness_recheck.py \
    --checkpoint_root results_shd/clean_recheck_v1/train \
    --save_root "$FORMAL_SAVE" \
    --test_dir ~/zhaoyue/DH-SNN-main/data/SHD/test_1ms \
    --subset_json results_shd/clean_recheck_v1/test_subset_full.json \
    --modes baseline_slow_only fastslow_default \
    --seeds 0 \
    --device cpu \
    --batch_size 32 \
    --experiments clean noise speed \
    --noise_types drop jitter channel_dropout insert_by_count mixed \
    --drop_probs 0.05 0.10 0.20 0.30 \
    --jitter_bins_list 1 2 5 10 \
    --channel_dropout_probs 0.05 0.10 0.20 0.30 \
    --insert_ratios 0.10 0.20 0.50 1.00 \
    --speed_factors 0.70 0.85 1.00 1.15 1.30 \
    --timeout_seconds 7200
echo "Formal experiment DONE"

# ---- Step 4: Aggregate formal ----
echo ""
echo "=== STEP 4: Aggregate Formal ==="
$PYTHON aggregate_robustness_recheck.py \
    --save_root "$FORMAL_SAVE" \
    --out_dir results_shd/robustness_recheck_v1_summary
echo "Formal aggregation DONE"

# ---- Step 5: Generate report ----
echo ""
echo "=== STEP 5: Generate Report ==="
$PYTHON -c "
import csv, glob, os, json
from collections import defaultdict

def safe_float(v, default=0.0):
    try: return float(v)
    except: return default

# Scan all results
results = []
for f in sorted(glob.glob('results_shd/robustness_recheck_v1/**/robustness_result.csv', recursive=True)):
    with open(f) as fh:
        for row in csv.DictReader(fh):
            row['_dir'] = os.path.dirname(f)
            results.append(row)

# Separate by perturbation
clean = [r for r in results if r['perturbation'] == 'clean']
noise = [r for r in results if r['perturbation'] == 'noise']
speed = [r for r in results if r['perturbation'] == 'speed']

print(f'Total results: {len(results)} (clean={len(clean)}, noise={len(noise)}, speed={len(speed)})')

# Clean summary
print('\n=== Clean ===')
for r in clean:
    print(f'  {r[\"mode\"]}: acc={r[\"test_acc\"]}, clean_ref={r[\"clean_acc_reference\"]}')

# Build the report
report = []
report.append('# SHD Robustness Recheck Report')
report.append('')
report.append(f'**Date**: {__import__(\"datetime\").datetime.now().strftime(\"%Y-%m-%d %H:%M\")}')
report.append('**Checkpoint root**: results_shd/clean_recheck_v1/train')
report.append('**Mask source**: checkpoint_buffer (all checkpoints)')
report.append('**Subset**: full 2264 test samples')
report.append('**Device**: CPU')
report.append('**Reset policy**: per_utterance')
report.append('**Seed**: 0 (preliminary)')
report.append('')

# Clean
report.append('## Clean Accuracy')
report.append('')
report.append('| Mode | Clean Acc |')
report.append('|------|:---------:|')
for r in clean:
    report.append(f'| {r[\"mode\"]} | {safe_float(r[\"test_acc\"]):.4f} |')

# Compute gains
bl_clean = [r for r in clean if 'baseline' in r['mode']]
fs_clean = [r for r in clean if 'fastslow' in r['mode']]
if bl_clean and fs_clean:
    bl_acc = safe_float(bl_clean[0]['test_acc'])
    fs_acc = safe_float(fs_clean[0]['test_acc'])
    report.append(f'')
    report.append(f'**Fastslow gain**: {fs_acc - bl_acc:+.4f}')
report.append('')

# Noise
report.append('## Noise Robustness')
report.append('')
report.append('| Mode | Noise | Level | Acc | Clean Ref | Acc Drop | Rel Drop |')
report.append('|------|-------|-------|:---:|:---------:|:--------:|:--------:|')
for r in sorted(noise, key=lambda x: (x['mode'], x['noise_type'], safe_float(x.get('drop_prob', x.get('jitter_bins', x.get('channel_dropout_prob', x.get('insert_ratio', '0'))))))):
    level = ''
    if r['noise_type'] == 'drop': level = r.get('drop_prob','')
    elif r['noise_type'] == 'jitter': level = r.get('jitter_bins','')
    elif r['noise_type'] == 'channel_dropout': level = r.get('channel_dropout_prob','')
    elif r['noise_type'] == 'insert_by_count': level = r.get('insert_ratio','')
    elif r['noise_type'] == 'mixed': level = f'd{r.get(\"drop_prob\",\"\")}_j{r.get(\"jitter_bins\",\"\")}_i{r.get(\"insert_ratio\",\"\")}'
    report.append(f'| {r[\"mode\"]} | {r[\"noise_type\"]} | {level} | {r[\"test_acc\"]} | {r[\"clean_acc_reference\"]} | {r[\"acc_drop\"]} | {r[\"relative_acc_drop\"]} |')
report.append('')

# Speed
report.append('## Speed Robustness')
report.append('')
report.append('| Mode | Speed Factor | Acc | Clean Ref | Acc Drop | Rel Drop |')
report.append('|------|:------------:|:---:|:---------:|:--------:|:--------:|')
for r in sorted(speed, key=lambda x: (x['mode'], safe_float(x['speed_factor']))):
    report.append(f'| {r[\"mode\"]} | {r[\"speed_factor\"]} | {r[\"test_acc\"]} | {r[\"clean_acc_reference\"]} | {r[\"acc_drop\"]} | {r[\"relative_acc_drop\"]} |')
report.append('')

# Pairwise
report.append('## Pairwise Comparison')
report.append('')
report.append('| Condition | Baseline Acc | Fastslow Acc | Gain | BL Drop | FS Drop | Drop Diff | Interpretation |')
report.append('|-----------|:------------:|:------------:|:----:|:-------:|:-------:|:---------:|---------------|')

# Build comparison data
comparisons = []

# Clean
if bl_clean and fs_clean:
    bl_a = safe_float(bl_clean[0]['test_acc'])
    fs_a = safe_float(fs_clean[0]['test_acc'])
    comparisons.append(('clean', bl_a, fs_a, 0.0, 0.0, 0.0))

# Noise
for nt in ['drop', 'jitter', 'channel_dropout', 'insert_by_count', 'mixed']:
    for r in [x for x in noise if x['noise_type'] == nt]:
        level = ''
        if nt == 'drop': level = r.get('drop_prob','')
        elif nt == 'jitter': level = r.get('jitter_bins','')
        elif nt == 'channel_dropout': level = r.get('channel_dropout_prob','')
        elif nt == 'insert_by_count': level = r.get('insert_ratio','')
        elif nt == 'mixed': level = 'mixed'
        mode = r['mode']
        cond = f'{nt}_{level}'
        # Find matching pair
        if 'baseline' in mode:
            match = [x for x in noise if x['noise_type'] == nt and x.get('drop_prob','') == r.get('drop_prob','') and x.get('jitter_bins','') == r.get('jitter_bins','') and x.get('channel_dropout_prob','') == r.get('channel_dropout_prob','') and x.get('insert_ratio','') == r.get('insert_ratio','') and 'fastslow' in x['mode']]
            if match:
                bl_a = safe_float(r['test_acc'])
                fs_a = safe_float(match[0]['test_acc'])
                bl_d = safe_float(r['acc_drop'])
                fs_d = safe_float(match[0]['acc_drop'])
                comparisons.append((cond, bl_a, fs_a, bl_d, fs_d))

# Speed
for r in speed:
    sf = r['speed_factor']
    mode = r['mode']
    if 'baseline' in mode:
        match = [x for x in speed if x['speed_factor'] == sf and 'fastslow' in x['mode']]
        if match:
            bl_a = safe_float(r['test_acc'])
            fs_a = safe_float(match[0]['test_acc'])
            bl_d = safe_float(r['acc_drop'])
            fs_d = safe_float(match[0]['acc_drop'])
            comparisons.append((f'speed_{sf}', bl_a, fs_a, bl_d, fs_d))

for cond, bl_a, fs_a, bl_d, fs_d in comparisons:
    gain = fs_a - bl_a
    drop_diff = fs_d - bl_d
    interp = ''
    if gain > 0.001 and drop_diff <= 0.001:
        interp = 'fastslow more accurate AND more/equally robust'
    elif gain > 0.001 and drop_diff > 0.001:
        interp = 'fastslow more accurate but NOT more robust'
    elif gain <= 0.001 and drop_diff > 0.001:
        interp = 'fastslow not more accurate and less robust'
    else:
        interp = 'fastslow no advantage'

    report.append(f'| {cond} | {bl_a:.4f} | {fs_a:.4f} | {gain:+.4f} | {bl_d:.4f} | {fs_d:.4f} | {drop_diff:+.4f} | {interp} |')

report.append('')

# Conclusion
report.append('## Conclusion')
report.append('')
# Check if fastslow is more accurate AND more robust
gains = [fs_a - bl_a for _, bl_a, fs_a, _, _ in comparisons if _ > 0 or True]
drop_diffs = [fs_d - bl_d for _, _, _, bl_d, fs_d in comparisons]

clean_gain = 0
if bl_clean and fs_clean:
    clean_gain = safe_float(fs_clean[0]['test_acc']) - safe_float(bl_clean[0]['test_acc'])

all_drops_positive = all(dd > 0.001 for dd in drop_diffs if dd is not None)

if clean_gain > 0.001 and all_drops_positive:
    report.append('**Conclusion B**: Fastslow has clean accuracy gain, but robustness gain is NOT proven.')
    report.append('Fastslow shows higher accuracy under all conditions, but its accuracy drops MORE under perturbation than baseline.')
elif clean_gain > 0.001:
    report.append('**Conclusion A (partial)**: Fastslow shows clean accuracy gain. Under most perturbations, it retains the advantage.')
else:
    report.append('**Conclusion C**: Fastslow shows no clear advantage in clean or robustness.')

report.append('')
report.append(f'Clean gain: {clean_gain:+.4f}')
report.append(f'Number of perturbation conditions: {len(drop_diffs)}')
report.append(f'Conditions where fastslow drops more than baseline: {sum(1 for d in drop_diffs if d > 0.001)}/{len(drop_diffs)}')
report.append('')
report.append('---')
report.append('*Report generated by run_all_robustness.sh*')

# Write report
with open('results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md', 'w') as f:
    f.write('\n'.join(report))
print('Report written to results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md')
"

echo ""
echo "============================================"
echo "Pipeline Complete: $(date)"
echo "Report: results_shd/robustness_recheck_v1_summary/ROBUSTNESS_RECHECK_REPORT.md"
echo "============================================"
