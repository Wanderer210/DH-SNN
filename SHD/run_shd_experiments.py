#!/usr/bin/env python3
"""SHD Fast-Slow Formal Experiment Runner — 11 modes, resume, auto-summary."""

import os, sys, subprocess, argparse, csv, json, time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(SCRIPT_DIR, 'main_dense_fastslow.py')

# ---- Mode definitions --------------------------------------------------
MODE_CONFIGS = {
    'baseline_slow_only':       '--use_fast_weights 0 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random',
    'fastslow_default':         '--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random',
    'gamma_zero_control':       '--use_fast_weights 1 --gamma_fw 0.0 --eta_fw 0.001 --mask_type random',
    'eta_zero_control':         '--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.0 --mask_type random',
    'fastslow_stronger':        '--use_fast_weights 1 --gamma_fw 0.2 --eta_fw 0.001 --mask_type random',
    'fastslow_weaker':          '--use_fast_weights 1 --gamma_fw 0.05 --eta_fw 0.001 --mask_type random',
    'eta_larger':               '--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.002 --mask_type random',
    'eta_smaller':              '--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.0005 --mask_type random',
    'fastslow_random_mask':     '--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random',
    'fastslow_block_mask':      '--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type block',
    'fastslow_wide_clip':       '--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random --fast_clip 10.0',
}


def run_one(mode, seed, args):
    save_dir = os.path.join(args.save_root, mode, f'seed{seed}')
    log_csv = os.path.join(save_dir, 'log.csv')
    train_out = os.path.join(save_dir, 'train.out')

    # Resume / skip check
    if args.skip_completed and os.path.exists(log_csv):
        try:
            lines = sum(1 for _ in open(log_csv))
            if lines >= args.epochs + 1:
                print(f'  [SKIP]  {save_dir} ({lines - 1} epochs)')
                return True
        except: pass

    os.makedirs(save_dir, exist_ok=True)
    mode_args = MODE_CONFIGS[mode].split()
    cmd = [sys.executable, SCRIPT,
           '--epochs', str(args.epochs), '--seed', str(seed),
           '--batch_size', str(args.batch_size),
           '--device', args.device, '--gpu_id', str(args.gpu_id),
           '--cpu_only', str(args.cpu_only), '--amp', str(args.amp),
           '--deterministic', str(args.deterministic),
           '--log_gpu_memory', str(args.log_gpu_memory),
           '--train_dir', args.train_dir, '--test_dir', args.test_dir,
           '--save_dir', save_dir] + mode_args
    if args.log_fast_diag: cmd += ['--log_fast_diag', '1']

    print(f'  [RUN]  {save_dir} ({mode})')
    with open(train_out, 'w') as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)

    if result.returncode != 0:
        print(f'  [FAIL] {save_dir} (exit {result.returncode})')
        fail_csv = os.path.join(args.save_root, 'failed_runs.csv')
        with open(fail_csv, 'a', newline='') as f:
            csv.writer(f).writerow([mode, seed, result.returncode, save_dir])
        return False
    else:
        print(f'  [OK]   {save_dir}')
        return True


def main():
    parser = argparse.ArgumentParser(description='SHD Fast-Slow Experiment Runner')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--cpu_only', type=int, default=0)
    parser.add_argument('--amp', type=int, default=0)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--log_gpu_memory', type=int, default=1)
    parser.add_argument('--log_fast_diag', type=int, default=1)
    parser.add_argument('--modes', type=str, nargs='+',
                        default=['baseline_slow_only', 'fastslow_default',
                                 'gamma_zero_control', 'eta_zero_control',
                                 'fastslow_random_mask', 'fastslow_block_mask'],
                        help='Modes to run. Supports either space-separated names or a comma-separated string.')
    parser.add_argument('--train_dir', type=str, default='~/zhaoyue/DH-SNN-main/data/SHD/train_1ms')
    parser.add_argument('--test_dir', type=str, default='~/zhaoyue/DH-SNN-main/data/SHD/test_1ms')
    parser.add_argument('--save_root', type=str, default='results_shd/formal_gpu_v1')
    parser.add_argument('--skip_completed', type=int, default=1)
    parser.add_argument('--resume', type=int, default=1)
    args = parser.parse_args()

    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu_id))
    modes = []
    for item in args.modes:
        modes.extend([m.strip() for m in item.split(',') if m.strip()])
    for m in modes:
        if m not in MODE_CONFIGS:
            print(f'ERROR: unknown mode "{m}"'); return

    total = len(modes) * len(args.seeds)
    print(f'Experiment: {len(modes)} modes × {len(args.seeds)} seeds = {total} runs')
    print(f'Save root: {args.save_root}')
    print('=' * 60)

    ok, fail = 0, 0
    for mode in modes:
        for seed in args.seeds:
            if run_one(mode, seed, args): ok += 1
            else: fail += 1

    print(f'\nDone: {ok} OK, {fail} FAIL  ({ok + fail}/{total})')


if __name__ == '__main__':
    main()
