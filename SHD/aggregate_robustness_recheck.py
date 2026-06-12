#!/usr/bin/env python3
"""Aggregate robustness recheck results and produce summary report."""
import os, sys, csv, json, argparse, glob as globmod
from collections import defaultdict
import numpy as np


def read_robustness_csv(filepath):
    if not os.path.exists(filepath): return None
    with open(filepath) as f:
        for row in csv.DictReader(f):
            return row  # First row only
    return None


def scan_results(save_root):
    """Find all robustness_result.csv files."""
    results = []
    for dirpath, dirnames, filenames in os.walk(save_root):
        if 'robustness_result.csv' in filenames:
            row = read_robustness_csv(os.path.join(dirpath, 'robustness_result.csv'))
            if row:
                row['_result_dir'] = dirpath
                results.append(row)
    return results


def safe_float(v, default=0.0):
    try: return float(v)
    except (ValueError, TypeError): return default


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_root', type=str, default='results_shd/robustness_recheck_v1')
    parser.add_argument('--out_dir', type=str, default='results_shd/robustness_recheck_v1_summary')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    results = scan_results(args.save_root)
    print(f'Found {len(results)} robustness results')

    if not results:
        print('No results found!')
        return

    # ---- 1. Summary by run ----
    sum_fields = ['mode', 'seed', 'perturbation', 'noise_type', 'noise_level',
                  'speed_factor', 'subset_size', 'device', 'test_acc',
                  'clean_acc_reference', 'acc_drop', 'relative_acc_drop',
                  'W_fast_norm_mean', 'fast_current_ratio_mean', 'spike_rate_mean',
                  'branch_imbalance_ratio_mean', 'mask_source', 'mask_md5',
                  'checkpoint_path', 'status', 'notes', '_result_dir']

    with open(os.path.join(args.out_dir, 'robustness_summary_by_run.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sum_fields, extrasaction='ignore')
        w.writeheader()
        for r in results:
            # Compute noise_level
            nl = ''
            nt = r.get('noise_type', '')
            if nt == 'drop': nl = r.get('drop_prob', '')
            elif nt == 'jitter': nl = r.get('jitter_bins', '')
            elif nt == 'channel_dropout': nl = r.get('channel_dropout_prob', '')
            elif nt == 'insert_by_count': nl = r.get('insert_ratio', '')
            elif nt == 'mixed': nl = f"d{r.get('drop_prob','')}_j{r.get('jitter_bins','')}_i{r.get('insert_ratio','')}"
            r['noise_level'] = nl
            r['status'] = 'ok'
            w.writerow(r)

    # ---- Group for analysis ----
    # Separate clean, noise, speed
    clean_results = [r for r in results if r.get('perturbation') == 'clean']
    noise_results = [r for r in results if r.get('perturbation') == 'noise']
    speed_results = [r for r in results if r.get('perturbation') == 'speed']

    # ---- 2. Noise degradation table ----
    noise_rows = []
    if noise_results:
        grouped = defaultdict(list)
        for r in noise_results:
            key = (r.get('mode', ''), r.get('noise_type', ''), r.get('noise_level', ''))
            grouped[key].append(r)

        for (mode, nt, nl), grp in sorted(grouped.items()):
            accs = [safe_float(g['test_acc']) for g in grp]
            drops = [safe_float(g['acc_drop']) for g in grp]
            noise_rows.append({
                'mode': mode, 'noise_type': nt, 'noise_level': nl,
                'mean_acc': f'{np.mean(accs):.4f}', 'std_acc': f'{np.std(accs):.4f}',
                'mean_acc_drop': f'{np.mean(drops):.4f}', 'std_acc_drop': f'{np.std(drops):.4f}',
                'n_runs': len(grp),
            })

    # Add pairwise comparison columns
    if noise_rows:
        # Get baseline and fastslow rows for each noise condition
        by_condition = defaultdict(dict)
        for nr in noise_rows:
            key = (nr['noise_type'], nr['noise_level'])
            by_condition[key][nr['mode']] = nr

        for nr in noise_rows:
            mode = nr['mode']
            key = (nr['noise_type'], nr['noise_level'])
            if 'baseline_slow_only' in by_condition[key] and 'fastslow_default' in by_condition[key]:
                bl = by_condition[key]['baseline_slow_only']
                fs = by_condition[key]['fastslow_default']
                fs_acc = safe_float(fs['mean_acc'])
                bl_acc = safe_float(bl['mean_acc'])
                fs_drop = safe_float(fs['mean_acc_drop'])
                bl_drop = safe_float(bl['mean_acc_drop'])
                nr['fastslow_gain_vs_baseline'] = f'{fs_acc - bl_acc:.4f}'
                nr['fastslow_drop_minus_baseline_drop'] = f'{fs_drop - bl_drop:.4f}'
            else:
                nr['fastslow_gain_vs_baseline'] = ''
                nr['fastslow_drop_minus_baseline_drop'] = ''

    with open(os.path.join(args.out_dir, 'noise_degradation_table.csv'), 'w', newline='') as f:
        fields = ['mode', 'noise_type', 'noise_level', 'mean_acc', 'std_acc',
                  'mean_acc_drop', 'std_acc_drop', 'n_runs',
                  'fastslow_gain_vs_baseline', 'fastslow_drop_minus_baseline_drop']
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for nr in noise_rows: w.writerow(nr)

    # ---- 3. Speed degradation table ----
    speed_rows = []
    if speed_results:
        grouped = defaultdict(list)
        for r in speed_results:
            key = (r.get('mode', ''), r.get('speed_factor', ''))
            grouped[key].append(r)

        for (mode, sf), grp in sorted(grouped.items()):
            accs = [safe_float(g['test_acc']) for g in grp]
            drops = [safe_float(g['acc_drop']) for g in grp]
            speed_rows.append({
                'mode': mode, 'speed_factor': sf,
                'mean_acc': f'{np.mean(accs):.4f}', 'std_acc': f'{np.std(accs):.4f}',
                'mean_acc_drop': f'{np.mean(drops):.4f}', 'std_acc_drop': f'{np.std(drops):.4f}',
                'n_runs': len(grp),
            })

        by_sf = defaultdict(dict)
        for sr in speed_rows:
            by_sf[sr['speed_factor']][sr['mode']] = sr
        for sr in speed_rows:
            sf = sr['speed_factor']
            if 'baseline_slow_only' in by_sf[sf] and 'fastslow_default' in by_sf[sf]:
                bl = by_sf[sf]['baseline_slow_only']
                fs = by_sf[sf]['fastslow_default']
                sr['fastslow_gain_vs_baseline'] = f'{safe_float(fs["mean_acc"]) - safe_float(bl["mean_acc"]):.4f}'
                sr['fastslow_drop_minus_baseline_drop'] = f'{safe_float(fs["mean_acc_drop"]) - safe_float(bl["mean_acc_drop"]):.4f}'
            else:
                sr['fastslow_gain_vs_baseline'] = ''
                sr['fastslow_drop_minus_baseline_drop'] = ''

    with open(os.path.join(args.out_dir, 'speed_degradation_table.csv'), 'w', newline='') as f:
        fields = ['mode', 'speed_factor', 'mean_acc', 'std_acc', 'mean_acc_drop',
                  'std_acc_drop', 'n_runs', 'fastslow_gain_vs_baseline', 'fastslow_drop_minus_baseline_drop']
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for sr in speed_rows: w.writerow(sr)

    # ---- 4. Pairwise comparison ----
    pairwise_rows = []

    # Clean comparison
    bl_clean = [r for r in clean_results if r.get('mode') == 'baseline_slow_only']
    fs_clean = [r for r in clean_results if r.get('mode') == 'fastslow_default']
    if bl_clean and fs_clean:
        bl_acc = safe_float(bl_clean[0]['test_acc'])
        fs_acc = safe_float(fs_clean[0]['test_acc'])
        pairwise_rows.append({
            'condition': 'clean', 'baseline_acc': f'{bl_acc:.4f}', 'fastslow_acc': f'{fs_acc:.4f}',
            'fastslow_gain': f'{fs_acc - bl_acc:.4f}',
            'baseline_drop': '0.0', 'fastslow_drop': '0.0', 'drop_difference': '0.0',
            'interpretation': 'fastslow_more_accurate' if fs_acc > bl_acc else 'no_advantage',
        })

    # Noise pairwise
    by_noise_condition = defaultdict(dict)
    for nr in noise_rows:
        by_noise_condition[(nr['noise_type'], nr['noise_level'])][nr['mode']] = nr

    for (noise_type, noise_level), modes in sorted(by_noise_condition.items()):
        if 'baseline_slow_only' not in modes or 'fastslow_default' not in modes:
            continue
        bl = modes['baseline_slow_only']
        fs = modes['fastslow_default']
        bl_acc = safe_float(bl['mean_acc'])
        fs_acc = safe_float(fs['mean_acc'])
        bl_drop = safe_float(bl['mean_acc_drop'])
        fs_drop = safe_float(fs['mean_acc_drop'])
        gain = fs_acc - bl_acc
        drop_diff = fs_drop - bl_drop
        if gain > 0 and drop_diff <= 0: interp = 'fastslow_more_accurate_and_more_or_equally_robust'
        elif gain > 0 and drop_diff > 0: interp = 'fastslow_more_accurate_but_not_more_robust'
        elif gain <= 0 and drop_diff <= 0: interp = 'fastslow_not_more_accurate_but_more_or_equally_robust'
        else: interp = 'fastslow_neither_more_accurate_nor_more_robust'
        pairwise_rows.append({
            'condition': f'{noise_type}_{noise_level}',
            'baseline_acc': f'{bl_acc:.4f}',
            'fastslow_acc': f'{fs_acc:.4f}',
            'fastslow_gain': f'{gain:.4f}',
            'baseline_drop': f'{bl_drop:.4f}',
            'fastslow_drop': f'{fs_drop:.4f}',
            'drop_difference': f'{drop_diff:.4f}',
            'interpretation': interp,
        })

    # Speed pairwise
    by_speed_condition = defaultdict(dict)
    for sr in speed_rows:
        by_speed_condition[sr['speed_factor']][sr['mode']] = sr

    for speed_factor, modes in sorted(by_speed_condition.items(), key=lambda kv: safe_float(kv[0])):
        if speed_factor == '1.0':
            continue
        if 'baseline_slow_only' not in modes or 'fastslow_default' not in modes:
            continue
        bl = modes['baseline_slow_only']
        fs = modes['fastslow_default']
        bl_acc = safe_float(bl['mean_acc'])
        fs_acc = safe_float(fs['mean_acc'])
        bl_drop = safe_float(bl['mean_acc_drop'])
        fs_drop = safe_float(fs['mean_acc_drop'])
        gain = fs_acc - bl_acc
        drop_diff = fs_drop - bl_drop
        if gain > 0 and drop_diff <= 0: interp = 'fastslow_more_accurate_and_more_or_equally_robust'
        elif gain > 0 and drop_diff > 0: interp = 'fastslow_more_accurate_but_not_more_robust'
        elif gain <= 0 and drop_diff <= 0: interp = 'fastslow_not_more_accurate_but_more_or_equally_robust'
        else: interp = 'fastslow_neither_more_accurate_nor_more_robust'
        pairwise_rows.append({
            'condition': f'speed_{speed_factor}',
            'baseline_acc': f'{bl_acc:.4f}',
            'fastslow_acc': f'{fs_acc:.4f}',
            'fastslow_gain': f'{gain:.4f}',
            'baseline_drop': f'{bl_drop:.4f}',
            'fastslow_drop': f'{fs_drop:.4f}',
            'drop_difference': f'{drop_diff:.4f}',
            'interpretation': interp,
        })

    with open(os.path.join(args.out_dir, 'robustness_pairwise_comparison.csv'), 'w', newline='') as f:
        fields = ['condition', 'baseline_acc', 'fastslow_acc', 'fastslow_gain',
                  'baseline_drop', 'fastslow_drop', 'drop_difference', 'interpretation']
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for pr in pairwise_rows: w.writerow(pr)

    print(f'Summary files written to {args.out_dir}/')
    print(f'  - robustness_summary_by_run.csv ({len(results)} rows)')
    print(f'  - noise_degradation_table.csv ({len(noise_rows)} rows)')
    print(f'  - speed_degradation_table.csv ({len(speed_rows)} rows)')
    print(f'  - robustness_pairwise_comparison.csv ({len(pairwise_rows)} rows)')


if __name__ == '__main__':
    main()
