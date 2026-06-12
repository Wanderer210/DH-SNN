#!/usr/bin/env python3
"""
Analyze fast-slow experiment results.

Recursively reads all log.csv files under results_fastslow_extended/,
computes per-run metrics (final_acc, best_acc, best_epoch, epoch_to_0.96,
epoch_to_0.97), and outputs:
  - summary_all_runs.csv       (one row per run)
  - summary_grouped_mean_std.csv (grouped by experiment / mode / condition)
"""

import os
import sys
import csv
import glob
import argparse
import numpy as np
from collections import defaultdict


def parse_dir_structure(dirpath):
    """Extract experiment metadata from directory path.

    Directory structure:
      results_fastslow_extended/{experiment}/{mode}/seed{seed}/

    Returns dict with keys: experiment, mode, seed
    """
    parts = dirpath.rstrip('/').split('/')
    # Find the relative path from results_fastslow_extended
    try:
        idx = parts.index('results_fastslow_extended')
    except ValueError:
        idx = -1
        for i, p in enumerate(parts):
            if p == 'results_fastslow_extended':
                idx = i
                break

    if idx < 0 or len(parts) - idx < 3:
        return {}

    rel = parts[idx + 1:]  # [experiment, mode, seedN]
    info = {'experiment': rel[0] if len(rel) > 0 else 'unknown'}

    # Mode is the directory containing seedN/ or directly containing log.csv
    if len(rel) >= 2 and rel[1].startswith('seed'):
        info['mode'] = rel[0]  # when structure is experiment/seedN/
        info['seed'] = rel[1].replace('seed', '')
    elif len(rel) >= 3 and rel[2].startswith('seed'):
        info['mode'] = rel[1]
        info['seed'] = rel[2].replace('seed', '')
    elif len(rel) >= 2:
        info['mode'] = rel[1]
        info['seed'] = 'unknown'
    else:
        info['mode'] = 'unknown'
        info['seed'] = 'unknown'

    return info


def read_log_csv(filepath):
    """Read a log.csv and return list of dicts."""
    rows = []
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def compute_metrics(rows):
    """Compute per-run metrics from log rows."""
    if not rows:
        return {}

    epochs = [int(r['epoch']) for r in rows]
    losses = [float(r['train_loss']) for r in rows]
    accs = [float(r['train_acc']) for r in rows]

    final_loss = losses[-1]
    final_acc = accs[-1]
    best_acc = max(accs)
    best_epoch = epochs[accs.index(best_acc)]

    # epoch_to_0.96: first epoch where acc >= 0.96
    epoch_to_096 = np.nan
    for e, a in zip(epochs, accs):
        if a >= 0.96:
            epoch_to_096 = e
            break

    # epoch_to_0.97: first epoch where acc >= 0.97
    epoch_to_097 = np.nan
    for e, a in zip(epochs, accs):
        if a >= 0.97:
            epoch_to_097 = e
            break

    # Extract hyperparams from first row
    first = rows[0]

    return {
        'epochs': len(rows),
        'final_loss': final_loss,
        'final_acc': final_acc,
        'best_acc': best_acc,
        'best_epoch': best_epoch,
        'epoch_to_0.96': epoch_to_096,
        'epoch_to_0.97': epoch_to_097,
        'use_fast_weights': first.get('use_fast_weights', ''),
        'gamma_fw': first.get('gamma_fw', ''),
        'eta_fw': first.get('eta_fw', ''),
        'lambda_fw': first.get('lambda_fw', ''),
        'rho_pre': first.get('rho_pre', ''),
        'rho_post': first.get('rho_post', ''),
        'fast_clip': first.get('fast_clip', ''),
        'disable_fast_update': first.get('disable_fast_update', ''),
    }


def group_runs(all_runs):
    """Group runs by (experiment, mode, condition_key) and compute mean/std."""
    groups = defaultdict(list)
    for run in all_runs:
        # Build a condition key from relevant hyperparams
        parts = []
        exp = run.get('experiment', 'unknown')
        mode = run.get('mode', 'unknown')
        # Include key hyperparams in grouping
        ufw = run.get('use_fast_weights', '')
        gamma = run.get('gamma_fw', '')
        eta = run.get('eta_fw', '')
        lam = run.get('lambda_fw', '')
        dis = run.get('disable_fast_update', '')
        parts = [exp, mode, str(ufw), str(gamma), str(eta), str(lam), str(dis)]
        key = '|'.join(parts)
        groups[key].append(run)

    return groups


def main():
    parser = argparse.ArgumentParser(description='Analyze fastslow experiment results')
    parser.add_argument('--results_dir', type=str,
                        default='results_fastslow_extended',
                        help='path to results directory')
    parser.add_argument('--output_prefix', type=str, default='',
                        help='prefix for output files')
    args = parser.parse_args()

    results_dir = args.results_dir
    if not os.path.isdir(results_dir):
        print(f'Error: results directory not found: {results_dir}')
        sys.exit(1)

    # Find all log.csv files
    log_files = sorted(glob.glob(os.path.join(results_dir, '**', 'log.csv'),
                                 recursive=True))
    print(f'Found {len(log_files)} log.csv files')

    # Parse all runs
    all_runs = []
    for lf in log_files:
        dirpath = os.path.dirname(lf)
        info = parse_dir_structure(dirpath)
        rows = read_log_csv(lf)
        metrics = compute_metrics(rows)
        run = {**info, **metrics, 'path': lf}
        all_runs.append(run)

    if not all_runs:
        print('No runs found. Exiting.')
        return

    # ---- summary_all_runs.csv -----------------------------------------
    prefix = args.output_prefix
    all_path = os.path.join(results_dir,
                            f'{prefix}summary_all_runs.csv')
    all_fields = [
        'experiment', 'mode', 'seed',
        'epochs', 'final_loss', 'final_acc', 'best_acc', 'best_epoch',
        'epoch_to_0.96', 'epoch_to_0.97',
        'use_fast_weights', 'gamma_fw', 'eta_fw', 'lambda_fw',
        'rho_pre', 'rho_post', 'fast_clip', 'disable_fast_update',
    ]
    with open(all_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_fields, extrasaction='ignore')
        writer.writeheader()
        for run in all_runs:
            writer.writerow(run)
    print(f'Saved: {all_path}  ({len(all_runs)} runs)')

    # ---- summary_grouped_mean_std.csv ---------------------------------
    groups = group_runs(all_runs)
    grouped_path = os.path.join(results_dir,
                                f'{prefix}summary_grouped_mean_std.csv')
    metric_keys = [
        'final_loss', 'final_acc', 'best_acc', 'best_epoch',
        'epoch_to_0.96', 'epoch_to_0.97',
    ]
    group_fields = [
        'experiment', 'mode', 'use_fast_weights', 'gamma_fw', 'eta_fw',
        'lambda_fw', 'disable_fast_update', 'n_seeds',
    ]
    for mk in metric_keys:
        group_fields += [f'{mk}_mean', f'{mk}_std']

    with open(grouped_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=group_fields, extrasaction='ignore')
        writer.writeheader()
        for key, runs in sorted(groups.items()):
            parts = key.split('|')
            row = {
                'experiment': parts[0] if len(parts) > 0 else '',
                'mode': parts[1] if len(parts) > 1 else '',
                'use_fast_weights': parts[2] if len(parts) > 2 else '',
                'gamma_fw': parts[3] if len(parts) > 3 else '',
                'eta_fw': parts[4] if len(parts) > 4 else '',
                'lambda_fw': parts[5] if len(parts) > 5 else '',
                'disable_fast_update': parts[6] if len(parts) > 6 else '',
                'n_seeds': len(runs),
            }
            for mk in metric_keys:
                vals = [r[mk] for r in runs
                        if mk in r and not (isinstance(r[mk], float)
                                            and np.isnan(r[mk]))]
                if vals:
                    row[f'{mk}_mean'] = np.mean(vals)
                    row[f'{mk}_std'] = np.std(vals) if len(vals) > 1 else 0.0
                else:
                    row[f'{mk}_mean'] = np.nan
                    row[f'{mk}_std'] = np.nan
            writer.writerow(row)
    print(f'Saved: {grouped_path}  ({len(groups)} groups)')

    # ---- quick summary ------------------------------------------------
    print()
    print('=' * 70)
    print(' QUICK SUMMARY')
    print('=' * 70)
    for key, runs in sorted(groups.items()):
        parts = key.split('|')
        exp, mode = parts[0], parts[1]
        if len(runs) > 0:
            accs = [r['best_acc'] for r in runs]
            print(f'  {exp:30s} | {mode:25s} | n={len(runs)} | '
                  f'best_acc={np.mean(accs):.4f}±{np.std(accs):.4f}')


if __name__ == '__main__':
    main()
