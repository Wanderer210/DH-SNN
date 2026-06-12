#!/usr/bin/env python3
"""
Plot fast-slow experiment results.

Reads log.csv files from results_fastslow_extended/ and generates:
  1. Training curves (acc) — baseline vs fastslow vs ablation
  2. Training curves (loss) — baseline vs fastslow vs ablation
  3. Long delay acc curves
  4. High noise bar chart
  5. epoch_to_0.96 / epoch_to_0.97 comparison
  6. Fast weight internal statistics
"""

import os
import sys
import csv
import glob
import argparse
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ #
#  Helpers
# ------------------------------------------------------------------ #

def read_log(filepath):
    rows = []
    with open(filepath, 'r') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows

def find_runs(results_dir, experiment, mode, seed=None):
    """Find all matching log.csv files."""
    pattern = os.path.join(results_dir, experiment, mode, 'seed*', 'log.csv')
    if seed is not None:
        pattern = os.path.join(results_dir, experiment, mode,
                               f'seed{seed}', 'log.csv')
    return sorted(glob.glob(pattern))

def aggregate_curves(log_files):
    """Aggregate training curves across seeds. Returns dict of epoch->[accs, losses]."""
    curves = defaultdict(lambda: {'acc': [], 'loss': []})
    for lf in log_files:
        rows = read_log(lf)
        for row in rows:
            e = int(row['epoch'])
            curves[e]['acc'].append(float(row['train_acc']))
            curves[e]['loss'].append(float(row['train_loss']))
    return curves

def plot_mean_std(ax, curves, metric='acc', label='', color='blue', alpha=0.2):
    """Plot mean ± std over epochs."""
    epochs = sorted(curves.keys())
    means = [np.mean(curves[e][metric]) for e in epochs]
    stds = [np.std(curves[e][metric]) for e in epochs]
    ax.plot(epochs, means, label=label, color=color, linewidth=2)
    ax.fill_between(epochs,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=alpha, color=color)

# ------------------------------------------------------------------ #
#  Plot 1 & 2: Training curves (acc + loss)
# ------------------------------------------------------------------ #

def plot_training_curves(results_dir, exp_name, out_dir):
    """Plot acc and loss curves for baseline, fastslow, ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    modes_config = [
        ('baseline', 'Baseline', '#2196F3'),
        ('fastslow', 'Fast-Slow', '#FF5722'),
        ('ablation_no_update', 'Ablation (no update)', '#4CAF50'),
    ]

    for mode, label, color in modes_config:
        files = find_runs(results_dir, exp_name, mode)
        if not files:
            print(f'  Warning: no files for {exp_name}/{mode}')
            continue
        curves = aggregate_curves(files)
        plot_mean_std(ax1, curves, 'acc', label, color)
        plot_mean_std(ax2, curves, 'loss', label, color)

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'{exp_name} — Training Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title(f'{exp_name} — Training Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, f'fig1_training_curves_{exp_name}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')

# ------------------------------------------------------------------ #
#  Plot 3: Long delay acc curves
# ------------------------------------------------------------------ #

def plot_longdelay_curves(results_dir, out_dir):
    """Plot acc curves for long delay experiment."""
    exp_name = 'exp2_longdelay'
    fig, ax = plt.subplots(figsize=(8, 5))

    modes_config = [
        ('baseline', 'Baseline', '#2196F3'),
        ('fastslow', 'Fast-Slow', '#FF5722'),
        ('ablation_no_update', 'Ablation (no update)', '#4CAF50'),
    ]

    for mode, label, color in modes_config:
        files = find_runs(results_dir, exp_name, mode)
        if not files:
            continue
        curves = aggregate_curves(files)
        plot_mean_std(ax, curves, 'acc', label, color)

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Long Delay (T=200, remain=20) — Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, 'fig3_longdelay_acc.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')

# ------------------------------------------------------------------ #
#  Plot 4: High noise bar chart
# ------------------------------------------------------------------ #

def plot_noise_barchart(results_dir, out_dir):
    """Bar chart comparing best_acc across noise levels."""
    noise_levels = ['0.01', '0.05', '0.10']
    exp_names = ['exp1_baseline', 'exp3_noise005', 'exp3_noise010']
    modes = ['baseline', 'fastslow', 'ablation_no_update']
    mode_labels = ['Baseline', 'Fast-Slow', 'Ablation']
    colors = ['#2196F3', '#FF5722', '#4CAF50']

    data = {mode: [] for mode in modes}
    data_std = {mode: [] for mode in modes}

    for exp in exp_names:
        for mode in modes:
            files = find_runs(results_dir, exp, mode)
            if not files:
                data[mode].append(0)
                data_std[mode].append(0)
                continue
            best_accs = []
            for lf in files:
                rows = read_log(lf)
                accs = [float(r['train_acc']) for r in rows]
                best_accs.append(max(accs))
            data[mode].append(np.mean(best_accs))
            data_std[mode].append(np.std(best_accs))

    x = np.arange(len(noise_levels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (mode, label, color) in enumerate(zip(modes, mode_labels, colors)):
        bars = ax.bar(x + i * width, data[mode], width,
                      yerr=data_std[mode], label=label, color=color,
                      edgecolor='white', capsize=3)

    ax.set_xlabel('Noise Rate')
    ax.set_ylabel('Best Accuracy')
    ax.set_title('Noise Robustness Comparison')
    ax.set_xticks(x + width)
    ax.set_xticklabels(noise_levels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(out_dir, 'fig4_noise_barchart.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')

# ------------------------------------------------------------------ #
#  Plot 5: epoch_to_0.96 / epoch_to_0.97 comparison
# ------------------------------------------------------------------ #

def plot_convergence_speed(results_dir, out_dir):
    """Compare epoch_to_0.96 and epoch_to_0.97 across modes."""
    exp_name = 'exp1_baseline'
    modes = ['baseline', 'fastslow', 'ablation_no_update']
    mode_labels = ['Baseline', 'Fast-Slow', 'Ablation']
    colors = ['#2196F3', '#FF5722', '#4CAF50']

    thresholds = ['0.96', '0.97']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, thresh in enumerate(thresholds):
        ax = axes[idx]
        key = f'epoch_to_{thresh.replace(".", "_")}'
        field = f'epoch_to_{thresh}'

        means = []
        stds = []
        for mode in modes:
            files = find_runs(results_dir, exp_name, mode)
            vals = []
            for lf in files:
                rows = read_log(lf)
                epochs = [int(r['epoch']) for r in rows]
                accs = [float(r['train_acc']) for r in rows]
                val = np.nan
                for e, a in zip(epochs, accs):
                    if a >= float(thresh):
                        val = e
                        break
                vals.append(val)
            valid = [v for v in vals if not np.isnan(v)]
            means.append(np.mean(valid) if valid else np.nan)
            stds.append(np.std(valid) if len(valid) > 1 else 0)

        bars = ax.bar(mode_labels, means, color=colors,
                      edgecolor='white')
        for bar, std, mean in zip(bars, stds, means):
            if not np.isnan(mean):
                ax.errorbar(bar.get_x() + bar.get_width() / 2,
                            mean, yerr=std, fmt='none',
                            ecolor='black', capsize=4)
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.3,
                        f'{mean:.1f}', ha='center', va='bottom',
                        fontsize=9)

        ax.set_title(f'Epoch to Reach Acc ≥ {thresh} (lower is better)')
        ax.set_ylabel('Epoch')
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(out_dir, 'fig5_convergence_speed.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')

# ------------------------------------------------------------------ #
#  Plot 6: Fast weight internal statistics
# ------------------------------------------------------------------ #

def plot_fast_stats(results_dir, out_dir):
    """Plot fast_stats.csv curves."""
    exp_name = 'exp1_baseline'
    # Find all fast_stats.csv under fastslow mode
    pattern = os.path.join(results_dir, exp_name, 'fastslow',
                           'seed*', 'fast_stats.csv')
    stats_files = sorted(glob.glob(pattern))

    if not stats_files:
        print('  No fast_stats.csv found — skipping internal stats plots')
        return

    # Aggregate across seeds
    all_epochs_data = defaultdict(lambda: defaultdict(list))
    for sf in stats_files:
        with open(sf, 'r') as f:
            for row in csv.DictReader(f):
                e = int(row['epoch'])
                for k, v in row.items():
                    if k != 'epoch':
                        try:
                            all_epochs_data[k][e].append(float(v))
                        except (ValueError, TypeError):
                            pass

    # Select key metrics to plot
    metrics = [
        ('W_fast_l2_norm', 'W_fast L2 Norm'),
        ('fast_to_slow_ratio', 'Fast/Slow Current Ratio'),
        ('W_fast_clip_saturation_ratio', 'Clip Saturation Ratio'),
        ('spike_rate', 'Spike Rate'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for idx, (key, title) in enumerate(metrics):
        ax = axes[idx]
        if key not in all_epochs_data:
            ax.set_title(f'{title} (no data)')
            continue
        epochs = sorted(all_epochs_data[key].keys())
        means = [np.mean(all_epochs_data[key][e]) for e in epochs]
        stds = [np.std(all_epochs_data[key][e]) for e in epochs]
        ax.plot(epochs, means, color='#FF5722', linewidth=2)
        ax.fill_between(epochs,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        alpha=0.2, color='#FF5722')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(key)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, 'fig6_fast_internal_stats.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')

    # Branch-specific plot
    branch_metrics = [
        ('branch0_W_fast_abs_mean', 'Branch 0', '#2196F3'),
        ('branch1_W_fast_abs_mean', 'Branch 1', '#4CAF50'),
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label, color in branch_metrics:
        if key not in all_epochs_data:
            continue
        epochs = sorted(all_epochs_data[key].keys())
        means = [np.mean(all_epochs_data[key][e]) for e in epochs]
        ax.plot(epochs, means, label=label, color=color, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('|W_fast| Mean')
    ax.set_title('Branch-Specific W_fast Magnitude')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, 'fig6_branch_W_fast.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')

# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description='Plot fastslow experiment results')
    parser.add_argument('--results_dir', type=str,
                        default='results_fastslow_extended',
                        help='path to results directory')
    args = parser.parse_args()

    results_dir = args.results_dir
    out_dir = os.path.join(results_dir, 'figures')
    os.makedirs(out_dir, exist_ok=True)

    print(f'Results dir: {results_dir}')
    print(f'Output dir : {out_dir}')
    print()

    # Plot 1 & 2: Training curves
    print('Generating training curve plots...')
    plot_training_curves(results_dir, 'exp1_baseline', out_dir)

    # Plot 3: Long delay
    if os.path.isdir(os.path.join(results_dir, 'exp2_longdelay')):
        print('Generating long delay plots...')
        plot_longdelay_curves(results_dir, out_dir)

    # Plot 4: High noise bar chart
    print('Generating noise bar chart...')
    plot_noise_barchart(results_dir, out_dir)

    # Plot 5: Convergence speed
    print('Generating convergence speed plots...')
    plot_convergence_speed(results_dir, out_dir)

    # Plot 6: Fast stats
    print('Generating fast weight internal stats plots...')
    plot_fast_stats(results_dir, out_dir)

    print()
    print('All plots saved to:', out_dir)


if __name__ == '__main__':
    main()
