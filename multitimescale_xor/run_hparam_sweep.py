#!/usr/bin/env python3
"""Focused hyperparameter sweep for fast-slow weights.

Runs each (gamma, eta) combo with multiple seeds, directly importing
the training function (no subprocess). Much faster and more reliable.
"""

import os, sys, csv, time, argparse
import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from multi_xor_snn_fastslow import (
    get_batch, Dense_test_1layer_fastslow, parse_args as train_parse_args
)

RESULTS_BASE = os.path.join(SCRIPT_DIR, 'results_fastslow_extended', 'exp3_hparam')


def run_one_hparam(gamma, eta, seed, epochs=50, device='cuda:0'):
    """Run one hyperparameter configuration. Returns best_acc, final_acc, final_loss."""
    # Build args similar to command line
    class Args:
        pass
    a = Args()
    a.start_time = 10; a.coding_time = 10; a.remain_time = 5
    a.branch = 2
    a.use_fast_weights = True
    a.gamma_fw = gamma; a.eta_fw = eta
    a.lambda_fw = 0.95; a.rho_pre = 0.9; a.rho_post = 0.9
    a.fast_clip = 1.0; a.disable_fast_update = False
    a.lr = 0.01; a.batch_size = 500; a.epochs = epochs
    a.log_fast_stats = True; a.log_fast_diag = False
    a.time_steps = 100; a.noise_rate = 0.01
    a.overwrite = True
    a.seed = seed

    save_dir = os.path.join(RESULTS_BASE,
                            f'g{gamma}_e{eta}', f'seed{seed}')
    a.save_dir = save_dir

    # Skip if already complete
    log_csv = os.path.join(save_dir, 'log.csv')
    if os.path.exists(log_csv) and sum(1 for _ in open(log_csv)) >= 51:
        rows = list(csv.DictReader(open(log_csv)))
        accs = [float(r['train_acc']) for r in rows]
        return max(accs), accs[-1], float(rows[-1]['train_loss'])

    os.makedirs(save_dir, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    device_obj = torch.device(device)
    model = Dense_test_1layer_fastslow(40, 16, 2, a, device_obj).to(device_obj)

    from multi_xor_snn_fastslow import train
    train(model, a, device_obj)

    # Read results
    if os.path.exists(log_csv):
        rows = list(csv.DictReader(open(log_csv)))
        accs = [float(r['train_acc']) for r in rows]
        return max(accs), accs[-1], float(rows[-1]['train_loss'])
    return 0.0, 0.0, 999.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seeds', type=str, default='1,2,3')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = f'cuda:0'

    seeds = [int(s) for s in args.seeds.split(',')]

    # Focus on key combos: lower gamma and eta values heavily downweight the
    # disruptive fast weights while still allowing some adaptation.
    gammas = [0.001, 0.003, 0.01, 0.03, 0.1]
    etas   = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]

    total = len(gammas) * len(etas) * len(seeds)
    results = []
    done = 0

    print(f'Hyperparameter sweep: {len(gammas)} gamma × {len(etas)} eta × {len(seeds)} seeds = {total} runs')
    print('=' * 70)
    print(f'{"gamma":>8}  {"eta":>10}  {"seed":>5}  {"best_acc":>9}  {"final_acc":>10}  {"final_loss":>11}')
    print('-' * 70)

    for gamma in gammas:
        for eta in etas:
            for seed in seeds:
                best, final_acc, final_loss = run_one_hparam(
                    gamma, eta, seed, args.epochs, device)
                results.append({
                    'gamma': gamma, 'eta': eta, 'seed': seed,
                    'best_acc': best, 'final_acc': final_acc,
                    'final_loss': final_loss,
                })
                done += 1
                print(f'{gamma:8.4f}  {eta:10.1e}  {seed:5d}  {best:9.4f}  {final_acc:10.4f}  {final_loss:11.4f}')

    # ---- Summary by (gamma, eta) ---------------------------------------
    print('\n' + '=' * 70)
    print('SUMMARY (mean ± std over seeds)')
    print('=' * 70)
    print(f'{"gamma":>8}  {"eta":>10}  {"best_acc":>16}  {"final_acc":>17}')
    print('-' * 70)

    from collections import defaultdict
    grouped = defaultdict(list)
    for r in results:
        key = (r['gamma'], r['eta'])
        grouped[key].append(r)

    summary_path = os.path.join(RESULTS_BASE, 'hparam_summary.csv')
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'gamma', 'eta', 'best_acc_mean', 'best_acc_std',
            'final_acc_mean', 'final_acc_std', 'final_loss_mean', 'final_loss_std'])
        writer.writeheader()
        for (gamma, eta) in sorted(grouped.keys()):
            runs = grouped[(gamma, eta)]
            bests = [r['best_acc'] for r in runs]
            finals = [r['final_acc'] for r in runs]
            losses = [r['final_loss'] for r in runs]
            print(f'{gamma:8.4f}  {eta:10.1e}  {np.mean(bests):9.4f}±{np.std(bests):.4f}  {np.mean(finals):10.4f}±{np.std(finals):.4f}')
            writer.writerow({
                'gamma': gamma, 'eta': eta,
                'best_acc_mean': np.mean(bests), 'best_acc_std': np.std(bests),
                'final_acc_mean': np.mean(finals), 'final_acc_std': np.std(finals),
                'final_loss_mean': np.mean(losses), 'final_loss_std': np.std(losses),
            })

    print(f'\nSummary saved to: {summary_path}')

    # Report baseline comparison
    baseline_best = 0.9694  # from Exp 1
    print(f'\nBaseline best_acc: {baseline_best:.4f}')
    print('Configs where fastslow >= baseline - 0.005:')
    found = False
    for (gamma, eta) in sorted(grouped.keys()):
        runs = grouped[(gamma, eta)]
        mean_best = np.mean([r['best_acc'] for r in runs])
        if mean_best >= baseline_best - 0.005:
            print(f'  gamma={gamma}, eta={eta}: best_acc={mean_best:.4f}')
            found = True
    if not found:
        print('  (none found)')


if __name__ == '__main__':
    main()
