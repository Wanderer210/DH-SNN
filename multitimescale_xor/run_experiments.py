#!/usr/bin/env python3
"""Reliable experiment runner for fast-slow DH-SNN experiments.

Runs each experiment in a subprocess with automatic retries on failure.
"""

import os, sys, subprocess, time, argparse, itertools

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_SCRIPT = os.path.join(SCRIPT_DIR, 'multi_xor_snn_fastslow.py')

BASE_ARGS = [
    '--epochs', '50', '--branch', '2', '--batch_size', '500',
    '--noise_rate', '0.01', '--time_steps', '100', '--remain_time', '5',
    '--coding_time', '10', '--start_time', '10', '--log_fast_stats', '1',
    '--overwrite', '1',
]

# Experiment 1 configurations
EXP1_MODES = {
    'baseline': ['--use_fast_weights', '0'],
    'fastslow': ['--use_fast_weights', '1', '--gamma_fw', '0.1', '--eta_fw', '0.001',
                 '--lambda_fw', '0.95', '--rho_pre', '0.9', '--rho_post', '0.9', '--fast_clip', '1.0'],
    'ablation_no_update': ['--use_fast_weights', '1', '--gamma_fw', '0.1', '--eta_fw', '0.001',
                           '--lambda_fw', '0.95', '--rho_pre', '0.9', '--rho_post', '0.9',
                           '--fast_clip', '1.0', '--disable_fast_update', '1'],
    'gamma_zero': ['--use_fast_weights', '1', '--gamma_fw', '0.0', '--eta_fw', '0.001',
                   '--lambda_fw', '0.95', '--rho_pre', '0.9', '--rho_post', '0.9', '--fast_clip', '1.0'],
    'eta_zero': ['--use_fast_weights', '1', '--gamma_fw', '0.1', '--eta_fw', '0.0',
                 '--lambda_fw', '0.95', '--rho_pre', '0.9', '--rho_post', '0.9', '--fast_clip', '1.0'],
}

RESULTS_BASE = os.path.join(SCRIPT_DIR, 'results_fastslow_extended')


def run_one(exp_name, mode, seed, extra_args, max_retries=3):
    """Run one experiment. Returns True on success."""
    save_dir = os.path.join(RESULTS_BASE, exp_name, mode, f'seed{seed}')
    log_csv = os.path.join(save_dir, 'log.csv')
    train_out = os.path.join(save_dir, 'train.out')

    # Check if already complete
    if os.path.exists(log_csv):
        lines = sum(1 for _ in open(log_csv))
        if lines >= 51:  # 1 header + 50 epochs
            print(f'  [SKIP] {save_dir} already complete ({lines} lines)')
            return True
        else:
            print(f'  [RETRY] {save_dir} incomplete ({lines} lines)')

    os.makedirs(save_dir, exist_ok=True)

    args = [sys.executable, TRAIN_SCRIPT,
            '--seed', str(seed),
            '--save_dir', save_dir] + BASE_ARGS + extra_args

    for attempt in range(1, max_retries + 1):
        print(f'  [RUN]  {save_dir} (attempt {attempt}/{max_retries})')
        with open(train_out, 'w') as f:
            result = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT,
                                    cwd=SCRIPT_DIR)

        if result.returncode == 0 and os.path.exists(log_csv):
            lines = sum(1 for _ in open(log_csv))
            if lines >= 51:
                print(f'  [OK]   {save_dir} ({lines} lines)')
                return True
            else:
                print(f'  [INCOMPLETE] {save_dir} ({lines} lines), retrying...')
        else:
            print(f'  [FAIL] {save_dir} (exit {result.returncode}), retrying...')

        # Clean up partial results
        for f in [log_csv, train_out]:
            if os.path.exists(f):
                os.remove(f)
        time.sleep(2)

    print(f'  [GAVEUP] {save_dir} after {max_retries} attempts')
    return False


def run_exp1(seeds, modes=None):
    """Experiment 1: Multi-seed baseline comparison."""
    if modes is None:
        modes = list(EXP1_MODES.keys())

    total = len(seeds) * len(modes)
    ok = 0
    fail = 0

    print(f'Experiment 1: {total} runs ({len(seeds)} seeds × {len(modes)} modes)')
    print('=' * 60)

    for seed in seeds:
        print(f'\n--- Seed {seed} ---')
        for mode in modes:
            extra_args = EXP1_MODES[mode]
            if run_one('exp1_baseline', mode, seed, extra_args):
                ok += 1
            else:
                fail += 1

    print(f'\n=== Done: {ok} OK, {fail} FAIL ===')
    return ok, fail


def run_hparam_search(seeds):
    """Task 3: Hyperparameter search over gamma × eta."""
    gamma_vals = [0.001, 0.003, 0.01, 0.03, 0.1]
    eta_vals = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]

    total = len(gamma_vals) * len(eta_vals) * len(seeds)
    ok = 0; fail = 0

    print(f'Hyperparameter search: {len(gamma_vals)} gamma × {len(eta_vals)} eta × {len(seeds)} seeds = {total} runs')
    print('=' * 60)

    for gamma in gamma_vals:
        for eta in eta_vals:
            mode_name = f'g{gamma}_e{eta}'
            extra_args = ['--use_fast_weights', '1',
                          '--gamma_fw', str(gamma),
                          '--eta_fw', str(eta),
                          '--lambda_fw', '0.95',
                          '--rho_pre', '0.9', '--rho_post', '0.9',
                          '--fast_clip', '1.0',
                          '--log_fast_stats', '1']
            for seed in seeds:
                if run_one('exp3_hparam', mode_name, seed, extra_args):
                    ok += 1
                else:
                    fail += 1

    print(f'\n=== Hyperparam search done: {ok} OK, {fail} FAIL ===')
    return ok, fail


def run_exp2_longdelay(seeds, fastslow_configs=None):
    """Task 4: Long delay experiment.

    fastslow_configs: list of (name, extra_args) tuples for top fastslow configs.
    """
    time_steps_vals = [200, 300]
    remain_vals = [20, 50]

    # Build modes: baseline + gamma_zero + eta_zero + top fastslow configs
    modes = {
        'baseline': ['--use_fast_weights', '0'],
        'gamma_zero': ['--use_fast_weights', '1', '--gamma_fw', '0.0', '--eta_fw', '0.001',
                       '--lambda_fw', '0.95', '--rho_pre', '0.9', '--rho_post', '0.9', '--fast_clip', '1.0',
                       '--log_fast_stats', '1'],
        'eta_zero': ['--use_fast_weights', '1', '--gamma_fw', '0.1', '--eta_fw', '0.0',
                     '--lambda_fw', '0.95', '--rho_pre', '0.9', '--rho_post', '0.9', '--fast_clip', '1.0',
                     '--log_fast_stats', '1'],
    }
    if fastslow_configs:
        for name, args in fastslow_configs:
            modes[f'fastslow_{name}'] = args + ['--log_fast_stats', '1']

    total_combos = len(time_steps_vals) * len(remain_vals) * len(modes) * len(seeds)
    print(f'Experiment 2 (long delay): {len(time_steps_vals)} T × {len(remain_vals)} remain × {len(modes)} modes × {len(seeds)} seeds = {total_combos} runs')
    print('=' * 60)

    ok = 0; fail = 0
    for ts in time_steps_vals:
        for rt in remain_vals:
            exp_name = f'exp2_longdelay_T{ts}_R{rt}'
            common = ['--time_steps', str(ts), '--remain_time', str(rt),
                      '--epochs', '50', '--branch', '2', '--batch_size', '500',
                      '--noise_rate', '0.01', '--coding_time', '10', '--start_time', '10',
                      '--overwrite', '1']
            print(f'\n=== T={ts}, remain={rt} ===')
            for mode_name, extra_args in modes.items():
                for seed in seeds:
                    full_args = common + extra_args
                    if run_one(exp_name, mode_name, seed, full_args):
                        ok += 1
                    else:
                        fail += 1

    print(f'\n=== Exp 2 done: {ok} OK, {fail} FAIL ===')
    return ok, fail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='exp1',
                        choices=['exp1', 'hparam', 'exp2'],
                        help='experiment name')
    parser.add_argument('--seeds', type=str, default='1,2,3,4,5',
                        help='comma-separated seeds')
    parser.add_argument('--modes', type=str, default='',
                        help='comma-separated modes (default: all)')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU index')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    seeds = [int(s.strip()) for s in args.seeds.split(',')]
    modes = [m.strip() for m in args.modes.split(',')] if args.modes else None

    if args.exp == 'exp1':
        run_exp1(seeds, modes)
    elif args.exp == 'hparam':
        run_hparam_search(seeds)
    elif args.exp == 'exp2':
        run_exp2_longdelay(seeds)


if __name__ == '__main__':
    main()
