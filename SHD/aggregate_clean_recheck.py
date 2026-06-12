#!/usr/bin/env python3
"""Aggregate clean recheck results and produce summary report."""
import os, sys, csv, json, argparse, glob as globmod
from collections import defaultdict


def read_csv_dict(filepath):
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return rows[0] if rows else None


def scan_results(save_root):
    """Scan all clean_result.csv files and return list of result dicts."""
    results = []
    for dirpath, dirnames, filenames in os.walk(save_root):
        if 'clean_result.csv' in filenames:
            rpath = os.path.join(dirpath, 'clean_result.csv')
            row = read_csv_dict(rpath)
            if row:
                row['_result_dir'] = dirpath
                results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_root', type=str, default='results_shd/clean_recheck_v1')
    parser.add_argument('--out_dir', type=str, default='results_shd/clean_recheck_v1_summary')
    parser.add_argument('--formal_gpu_root', type=str, default='results_shd/formal_gpu_v1')
    parser.add_argument('--robustness_report', type=str, default='results_shd/ROBUSTNESS_FINAL_REPORT.md')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Scan all clean recheck results ----
    results = scan_results(args.save_root)
    print(f'Found {len(results)} clean recheck results')

    if not results:
        print('No results found. Run evaluate_clean_consistent.py first.')
        return

    # ---- Write clean_recheck_summary_by_run.csv ----
    summary_fields = ['mode', 'seed', 'subset_size', 'device', 'batch_size',
                      'reset_fast_state', 'test_acc', 'test_loss', 'n_samples',
                      'mask_source', 'mask_md5', 'checkpoint_path', '_result_dir']
    with open(os.path.join(args.out_dir, 'clean_recheck_summary_by_run.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary_fields, extrasaction='ignore')
        w.writeheader()
        for r in results:
            w.writerow(r)

    # ---- Build comparison table ----
    # Group by mode, device, subset_size, batch_size, reset_fast_state
    grouped = defaultdict(list)
    for r in results:
        key = (r.get('mode', ''), r.get('subset_size', ''), r.get('device', ''),
               r.get('batch_size', ''), r.get('reset_fast_state', ''))
        grouped[key].append(r)

    # Read formal_gpu logged best
    formal_best = {}
    for mode_dir in sorted(os.listdir(args.formal_gpu_root)):
        mp = os.path.join(args.formal_gpu_root, mode_dir)
        if not os.path.isdir(mp) or mode_dir.startswith('_'):
            continue
        for sd in sorted(os.listdir(mp)):
            sp = os.path.join(mp, sd)
            if not os.path.isdir(sp):
                continue
            log_csv = os.path.join(sp, 'log.csv')
            if os.path.exists(log_csv):
                with open(log_csv) as f:
                    reader = csv.DictReader(f)
                    best = 0.0
                    for row in reader:
                        try:
                            b = float(row.get('best_test_acc', 0))
                            if b > best: best = b
                        except ValueError: pass
                formal_best[mode_dir] = {'best_test_acc': best, 'dir': sp}

    # Write comparison
    comp_rows = []
    for r in results:
        mode = r.get('mode', '')
        subset_name = f"size={r.get('subset_size', '')}"
        formal = formal_best.get(mode, {})

        comp_rows.append({
            'comparison': f'{mode} | {subset_name} | {r.get("device","")} bs={r.get("batch_size","")} {r.get("reset_fast_state","")}',
            'mode': mode,
            'subset_size': r.get('subset_size', ''),
            'device': r.get('device', ''),
            'batch_size': r.get('batch_size', ''),
            'reset_fast_state': r.get('reset_fast_state', ''),
            'clean_recheck_acc': r.get('test_acc', ''),
            'formal_gpu_logged_best': f'{formal.get("best_test_acc", ""):.4f}' if formal.get('best_test_acc') else '',
            'robustness_clean_old': '84.4' if mode == 'baseline_slow_only' else ('83.8' if mode == 'fastslow_default' else ''),
            'mask_source': r.get('mask_source', ''),
            'mask_md5': r.get('mask_md5', ''),
            'checkpoint_path': r.get('checkpoint_path', ''),
        })

    with open(os.path.join(args.out_dir, 'clean_recheck_comparison.csv'), 'w', newline='') as f:
        fields = ['comparison', 'mode', 'subset_size', 'device', 'batch_size',
                  'reset_fast_state', 'clean_recheck_acc', 'formal_gpu_logged_best',
                  'robustness_clean_old', 'mask_source', 'mask_md5', 'checkpoint_path']
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in comp_rows:
            w.writerow(r)

    # ---- Quick summary stats for report ----
    key_modes = ['baseline_slow_only', 'fastslow_default']
    for mode in key_modes:
        mode_results = [r for r in results if r.get('mode') == mode]
        if mode_results:
            print(f'\n{mode}:')
            for r in mode_results:
                print(f"  subset={r.get('subset_size')} dev={r.get('device')} "
                      f"bs={r.get('batch_size')} rs={r.get('reset_fast_state')} "
                      f"acc={r.get('test_acc')} mask_src={r.get('mask_source')}")

    print(f'\nAggregation complete. Output in {args.out_dir}/')


if __name__ == '__main__':
    main()
