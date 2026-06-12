#!/usr/bin/env python3
"""Plot fast-weight diagnostic data from fast_diag.csv."""

import os, sys, csv, glob, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_diag(filepath):
    rows = []
    with open(filepath, 'r') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def aggregate_by_timestep(rows):
    """Group rows by timestep and compute mean/std."""
    by_t = {}
    for r in rows:
        t = int(r['timestep'])
        if t not in by_t:
            by_t[t] = {k: [] for k in r.keys() if k not in ('epoch', 'timestep')}
        for k in by_t[t]:
            try:
                by_t[t][k].append(float(r[k]))
            except (ValueError, TypeError):
                pass

    result = {}
    for t in sorted(by_t.keys()):
        result[t] = {k: (np.mean(v), np.std(v)) for k, v in by_t[t].items() if v}
    return result


def plot_diag(diag_files, out_dir, label=''):
    if not diag_files:
        return

    all_rows = []
    for f in diag_files:
        all_rows.extend(read_diag(f))

    if not all_rows:
        return

    by_t = aggregate_by_timestep(all_rows)
    ts = sorted(by_t.keys())

    metrics = [
        ('W_fast_norm', 'W_fast L2 Norm over Sequence'),
        ('fast_current_ratio', 'Fast/Slow Current Ratio'),
        ('branch0_fast_ratio', 'Branch 0 Fast Current Ratio'),
        ('branch1_fast_ratio', 'Branch 1 Fast Current Ratio'),
        ('clip_saturation', 'Clip Saturation'),
        ('spike_rate', 'Spike Rate'),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for idx, (key, title) in enumerate(metrics):
        ax = axes[idx]
        if key not in by_t.get(ts[0], {}):
            continue
        means = [by_t[t][key][0] for t in ts]
        stds = [by_t[t][key][1] for t in ts]
        ax.plot(ts, means, linewidth=2)
        ax.fill_between(ts, [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)], alpha=0.2)
        ax.set_xlabel('Timestep')
        ax.set_ylabel(key)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Fast-Weight Per-Timestep Diagnostics {label}', fontsize=14)
    plt.tight_layout()
    path = os.path.join(out_dir, f'fast_diag_timeseries{label}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')

    # Branch comparison plot
    fig, ax = plt.subplots(figsize=(10, 5))
    for key, lbl, color in [('branch0_fast_ratio', 'Branch 0', '#2196F3'),
                             ('branch1_fast_ratio', 'Branch 1', '#FF5722')]:
        means = [by_t[t][key][0] for t in ts]
        ax.plot(ts, means, label=lbl, color=color, linewidth=2)
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Fast/Slow Ratio')
    ax.set_title(f'Branch-Specific Fast Current {label}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, f'branch_fast_ratio{label}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default='results_fastslow_extended')
    parser.add_argument('--exp', type=str, default='exp1_baseline')
    args = parser.parse_args()

    results_dir = args.results_dir
    out_dir = os.path.join(results_dir, 'figures')
    os.makedirs(out_dir, exist_ok=True)

    # Find all fast_diag.csv files
    diag_files = sorted(glob.glob(
        os.path.join(results_dir, args.exp, '**', 'fast_diag.csv'), recursive=True))

    if not diag_files:
        # Try looking for diag in any subdirectory
        diag_files = sorted(glob.glob(
            os.path.join(results_dir, '**', 'fast_diag.csv'), recursive=True))

    if not diag_files:
        print('No fast_diag.csv files found. Run with --log_fast_diag 1 first.')
        return

    print(f'Found {len(diag_files)} diag files')
    plot_diag(diag_files, out_dir)


if __name__ == '__main__':
    main()
