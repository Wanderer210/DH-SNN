#!/usr/bin/env python3
"""Aggregate SHD experiment results into summary CSVs and a final report."""

import os, sys, csv, json, argparse, glob, numpy as np
from collections import defaultdict


def read_log(path):
    rows = []
    with open(path, 'r') as f:
        for r in csv.DictReader(f): rows.append(r)
    return rows


def read_diag(path):
    if not os.path.exists(path): return {}
    rows = []
    with open(path, 'r') as f:
        for r in csv.DictReader(f): rows.append(r)
    if not rows: return {}
    # Compute means over timesteps from last diag dump
    last_epoch = max(int(r['epoch']) for r in rows)
    last_rows = [r for r in rows if int(r['epoch']) == last_epoch]
    means = {}
    for k in last_rows[0].keys():
        if k in ('epoch', 'timestep'): continue
        try: means[k] = np.mean([float(r[k]) for r in last_rows if r[k] != ''])
        except: pass
    # Also compute max across ALL epochs for key metrics
    all_vals = defaultdict(list)
    for r in rows:
        for k in r.keys():
            if k in ('epoch', 'timestep'): continue
            try: all_vals[k].append(float(r[k]))
            except: pass
    maxes = {f'max_{k}': np.max(v) for k, v in all_vals.items() if v}
    return {**means, **maxes}


def summarize_run(mode, seed, save_dir):
    log_csv = os.path.join(save_dir, 'log.csv')
    if not os.path.exists(log_csv):
        return {'mode': mode, 'seed': seed, 'status': 'no_log', 'error_message': 'log.csv missing'}

    try:
        rows = read_log(log_csv)
        if not rows: return {'mode': mode, 'seed': seed, 'status': 'empty_log'}
        accs = [float(r['test_acc']) for r in rows if r['test_acc'] != '0.0000']
        train_accs = [float(r['train_acc']) for r in rows]
        losses = [float(r['train_loss']) for r in rows]
        best = max(accs) if accs else 0
        best_epoch = accs.index(best) * 2 if accs else 0  # eval every 2 epochs
        final_test = float(rows[-1]['test_acc']) if rows[-1]['test_acc'] != '0.0000' else (accs[-1] if accs else 0)
        final_train = train_accs[-1] if train_accs else 0
        final_loss = losses[-1] if losses else 0

        result = {
            'mode': mode, 'seed': seed, 'status': 'success',
            'best_test_acc': best, 'best_epoch': best_epoch,
            'final_test_acc': final_test, 'final_train_acc': final_train,
            'final_loss': final_loss, 'n_epochs': len(rows),
        }

        # Diag
        diag = read_diag(os.path.join(save_dir, 'fast_diag.csv'))
        for k in ['W_fast_norm', 'fast_current_ratio', 'spike_rate',
                  'clip_saturation', 'branch_imbalance_ratio', 'branch_cv',
                  'branch_0_fast_ratio', 'branch_1_fast_ratio',
                  'branch_2_fast_ratio', 'branch_3_fast_ratio']:
            if k in diag: result[f'mean_{k}'] = diag[k]
            if f'max_{k}' in diag: result[f'max_{k}'] = diag[f'max_{k}']

        # GPU memory
        gpu_csv = os.path.join(save_dir, 'gpu_memory.csv')
        if os.path.exists(gpu_csv):
            gmem = read_log(gpu_csv)
            if gmem:
                result['max_gpu_allocated_mb'] = max(float(r['max_allocated_mb']) for r in gmem)
                result['max_gpu_reserved_mb'] = max(float(r['reserved_mb']) for r in gmem)

        # Config
        cfg = os.path.join(save_dir, 'config.json')
        if os.path.exists(cfg):
            c = json.load(open(cfg))
            for k in ['device', 'torch_version', 'cuda_version']:
                result[k] = c.get(k, '')

        return result

    except Exception as e:
        return {'mode': mode, 'seed': seed, 'status': 'error', 'error_message': str(e)}


def aggregate(save_root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    runs = []

    # Scan all mode/seed/ directories
    for mode_dir in sorted(glob.glob(os.path.join(save_root, '*/'))):
        mode = os.path.basename(mode_dir.rstrip('/'))
        for seed_dir in sorted(glob.glob(os.path.join(mode_dir, 'seed*/'))):
            seed = os.path.basename(seed_dir.rstrip('/')).replace('seed', '')
            r = summarize_run(mode, seed, seed_dir)
            runs.append(r)
            status = r.get('status', '?')
            best = r.get('best_test_acc', 0)
            print(f'  {mode}/seed{seed}: {status} best_acc={best:.4f}' if status == 'success' else f'  {mode}/seed{seed}: {status}')

    if not runs:
        print('No runs found.'); return

    # ---- summary_by_run.csv ----
    all_fields = ['mode', 'seed', 'status', 'best_test_acc', 'best_epoch',
                  'final_test_acc', 'final_train_acc', 'final_loss', 'n_epochs',
                  'mean_W_fast_norm', 'max_W_fast_norm',
                  'mean_fast_current_ratio', 'mean_spike_rate',
                  'max_clip_saturation', 'mean_branch_imbalance_ratio', 'max_branch_imbalance_ratio',
                  'mean_branch_cv', 'max_branch_cv',
                  'max_gpu_allocated_mb', 'max_gpu_reserved_mb',
                  'device', 'torch_version', 'cuda_version', 'error_message']
    with open(os.path.join(out_dir, 'summary_by_run.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=all_fields, extrasaction='ignore')
        w.writeheader()
        for r in runs: w.writerow(r)

    # ---- summary_by_mode.csv ----
    grouped = defaultdict(list)
    for r in runs:
        if r.get('status') == 'success': grouped[r['mode']].append(r)

    mode_fields = ['mode', 'n_seeds', 'n_success', 'mean_best_test_acc', 'std_best_test_acc',
                   'mean_final_test_acc', 'std_final_test_acc',
                   'mean_fast_current_ratio', 'std_fast_current_ratio',
                   'mean_branch_imbalance_ratio', 'std_branch_imbalance_ratio',
                   'mean_branch_cv', 'std_branch_cv',
                   'mean_max_gpu_allocated_mb']
    with open(os.path.join(out_dir, 'summary_by_mode.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=mode_fields, extrasaction='ignore')
        w.writeheader()
        for mode in sorted(grouped.keys()):
            rr = grouped[mode]
            bests = [r['best_test_acc'] for r in rr]
            finals = [r['final_test_acc'] for r in rr]
            fcrs = [r.get('mean_fast_current_ratio', 0) for r in rr]
            birs = [r.get('mean_branch_imbalance_ratio', 0) for r in rr]
            bcvs = [r.get('mean_branch_cv', 0) for r in rr]
            gpus = [r.get('max_gpu_allocated_mb', 0) for r in rr]
            w.writerow({
                'mode': mode, 'n_seeds': len(rr), 'n_success': len(rr),
                'mean_best_test_acc': np.mean(bests), 'std_best_test_acc': np.std(bests),
                'mean_final_test_acc': np.mean(finals), 'std_final_test_acc': np.std(finals),
                'mean_fast_current_ratio': np.mean(fcrs), 'std_fast_current_ratio': np.std(fcrs),
                'mean_branch_imbalance_ratio': np.mean(birs), 'std_branch_imbalance_ratio': np.std(birs),
                'mean_branch_cv': np.mean(bcvs), 'std_branch_cv': np.std(bcvs),
                'mean_max_gpu_allocated_mb': np.mean(gpus),
            })

    # ---- pairwise_comparison.csv ----
    pairs = [
        ('fastslow_default', 'baseline_slow_only', 'fastslow vs baseline'),
        ('gamma_zero_control', 'baseline_slow_only', 'gamma=0 vs baseline'),
        ('eta_zero_control', 'baseline_slow_only', 'eta=0 vs baseline'),
        ('fastslow_block_mask', 'fastslow_random_mask', 'block vs random mask'),
        ('fastslow_stronger', 'fastslow_default', 'stronger gamma vs default'),
        ('fastslow_weaker', 'fastslow_default', 'weaker gamma vs default'),
        ('eta_larger', 'fastslow_default', 'larger eta vs default'),
        ('eta_smaller', 'fastslow_default', 'smaller eta vs default'),
    ]
    pair_fields = ['comparison', 'mean_delta_best_test_acc', 'std_delta_best_test_acc',
                   'per_seed_delta', 'interpretation']
    with open(os.path.join(out_dir, 'pairwise_comparison.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=pair_fields, extrasaction='ignore')
        w.writeheader()
        for m1, m2, desc in pairs:
            r1 = grouped.get(m1, []); r2 = grouped.get(m2, [])
            if not r1 or not r2: continue
            seeds1 = {r['seed']: r['best_test_acc'] for r in r1}
            seeds2 = {r['seed']: r['best_test_acc'] for r in r2}
            common = sorted(set(seeds1.keys()) & set(seeds2.keys()))
            if not common: continue
            deltas = [seeds1[s] - seeds2[s] for s in common]
            mean_d = np.mean(deltas); std_d = np.std(deltas)
            interp = ('fastslow > baseline' if mean_d > 0.005 else
                      'fastslow < baseline' if mean_d < -0.005 else
                      'no significant difference')
            w.writerow({'comparison': desc,
                        'mean_delta_best_test_acc': mean_d, 'std_delta_best_test_acc': std_d,
                        'per_seed_delta': str([f'{d:.4f}' for d in deltas]),
                        'interpretation': interp})

    # ---- final_report.md ----
    report = [f'# SHD Fast-Slow Experiment Report\n',
              f'## Experiment Setup\n',
              f'- Save root: `{save_root}`\n',
              f'- Modes: {len(grouped)}\n',
              f'- Total runs: {len(runs)}\n\n',
              f'## Results by Mode\n\n',
              f'| Mode | Seeds | Best Acc (mean±std) | Final Acc | Fast Curr Ratio | Branch Imbalance |\n',
              f'|------|-------|---------------------|-----------|-----------------|------------------|\n']
    for mode in sorted(grouped.keys()):
        rr = grouped[mode]
        bests = [r['best_test_acc'] for r in rr]
        finals = [r['final_test_acc'] for r in rr]
        fcrs = [r.get('mean_fast_current_ratio', 0) for r in rr]
        birs = [r.get('mean_branch_imbalance_ratio', 0) for r in rr]
        report.append(f'| {mode} | {len(rr)} | {np.mean(bests):.4f}±{np.std(bests):.4f} | '
                      f'{np.mean(finals):.4f} | {np.mean(fcrs):.4f} | {np.mean(birs):.4f} |\n')

    report.append(f'\n## Pairwise Comparisons\n\n')
    report.append(f'| Comparison | Δ Best Acc | Interpretation |\n')
    report.append(f'|------------|-----------|----------------|\n')
    for m1, m2, desc in pairs:
        r1 = grouped.get(m1, []); r2 = grouped.get(m2, [])
        if not r1 or not r2: continue
        seeds1 = {r['seed']: r['best_test_acc'] for r in r1}
        seeds2 = {r['seed']: r['best_test_acc'] for r in r2}
        common = sorted(set(seeds1.keys()) & set(seeds2.keys()))
        if not common: continue
        deltas = [seeds1[s] - seeds2[s] for s in common]
        mean_d = np.mean(deltas)
        interp = ('fastslow > baseline' if mean_d > 0.005 else
                  'fastslow < baseline' if mean_d < -0.005 else 'no significant difference')
        report.append(f'| {desc} | {mean_d:+.4f} | {interp} |\n')

    report.append(f'\n## Failed Runs\n\n')
    failed = [r for r in runs if r.get('status') != 'success']
    if failed:
        for r in failed:
            report.append(f'- {r["mode"]}/seed{r["seed"]}: {r.get("error_message", "unknown")}\n')
    else:
        report.append('No failed runs.\n')

    report_path = os.path.join(out_dir, 'final_report.md')
    with open(report_path, 'w') as f: f.writelines(report)

    print(f'\nSaved: {out_dir}/summary_by_run.csv')
    print(f'Saved: {out_dir}/summary_by_mode.csv')
    print(f'Saved: {out_dir}/pairwise_comparison.csv')
    print(f'Saved: {report_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_root', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    args = parser.parse_args()
    aggregate(args.save_root, args.out_dir)
