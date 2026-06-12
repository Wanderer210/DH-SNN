#!/usr/bin/env python3
"""Batch runner for SHD robustness experiments."""

import os, sys, subprocess, argparse, csv, time

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluate_shd_robustness.py')

MODE_CONFIGS = {
    'baseline_slow_only':       ('--use_fast_weights','0','--mask_type','random','--gamma_fw','0.1','--eta_fw','0.001'),
    'fastslow_default':         ('--use_fast_weights','1','--gamma_fw','0.1','--eta_fw','0.001','--mask_type','random'),
    'gamma_zero_control':       ('--use_fast_weights','1','--gamma_fw','0.0','--eta_fw','0.001','--mask_type','random'),
    'eta_zero_control':         ('--use_fast_weights','1','--gamma_fw','0.1','--eta_fw','0.0','--mask_type','random'),
    'fastslow_random_mask':     ('--use_fast_weights','1','--gamma_fw','0.1','--eta_fw','0.001','--mask_type','random'),
    'fastslow_block_mask':      ('--use_fast_weights','1','--gamma_fw','0.1','--eta_fw','0.001','--mask_type','block'),
}


def run_one(cmd_args, save_dir):
    log_csv = os.path.join(save_dir, 'robustness_result.csv')
    if os.path.exists(log_csv):
        print(f'  [SKIP] {save_dir}')
        return True
    os.makedirs(save_dir, exist_ok=True)
    train_out = os.path.join(save_dir, 'train.out')
    print(f'  [RUN]  {save_dir}')
    result = subprocess.run(cmd_args, stdout=open(train_out,'w'), stderr=subprocess.STDOUT)
    ok = result.returncode == 0 and os.path.exists(log_csv)
    print(f'  [{"OK" if ok else "FAIL"}]  {save_dir}')
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, default='noise', choices=['noise','speed','speaker_adapt','all'])
    parser.add_argument('--modes', type=str, nargs='+', default=['baseline_slow_only','fastslow_default'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--gpu_id', type=int, default=0); parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--train_dir', type=str, default='~/zhaoyue/DH-SNN-main/data/SHD/train_1ms')
    parser.add_argument('--test_dir', type=str, default='~/zhaoyue/DH-SNN-main/data/SHD/test_1ms')
    parser.add_argument('--save_root', type=str, default='results_shd/robustness_smoke_v1')
    # Noise
    parser.add_argument('--noise_types', type=str, nargs='+', default=['drop'])
    parser.add_argument('--noise_levels', type=float, nargs='+', default=[0.1])
    # Speed
    parser.add_argument('--speed_factors', type=float, nargs='+', default=[0.85,1.15])
    # Speaker
    parser.add_argument('--support_sizes', type=int, nargs='+', default=[0,3])
    parser.add_argument('--speaker_adapt_modes', type=str, nargs='+',
                        default=['reset_per_utterance','carry_within_speaker'])
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512')
    base_cmd = [sys.executable, SCRIPT, '--epochs', str(args.epochs), '--batch_size', str(args.batch_size),
                '--gpu_id', str(args.gpu_id), '--device', 'cuda',
                '--train_dir', args.train_dir, '--test_dir', args.test_dir]

    ok, fail = 0, 0

    for mode in args.modes:
        for seed in args.seeds:
            mode_args = list(MODE_CONFIGS[mode])
            seed_cmd = base_cmd + ['--seed', str(seed), '--mode', mode] + mode_args

            if args.experiment in ('noise', 'all'):
                for nt in args.noise_types:
                    for nl in args.noise_levels:
                        save_dir = os.path.join(args.save_root, 'noise', mode, f'seed{seed}', f'{nt}_{nl}')
                        cond = seed_cmd + ['--perturbation','noise','--noise_type',nt,'--noise_levels',str(nl),
                                           '--save_dir', save_dir]
                        if run_one(cond, save_dir): ok += 1
                        else: fail += 1

            if args.experiment in ('speed', 'all'):
                for sf in args.speed_factors:
                    save_dir = os.path.join(args.save_root, 'speed', mode, f'seed{seed}', f'speed_{sf}')
                    cond = seed_cmd + ['--perturbation','speed','--speed_factors',str(sf),'--save_dir', save_dir]
                    if run_one(cond, save_dir): ok += 1
                    else: fail += 1

            if args.experiment in ('speaker_adapt', 'all'):
                save_dir = os.path.join(args.save_root, 'speaker_adapt', mode, f'seed{seed}')
                cond = seed_cmd + ['--perturbation','speaker_adapt',
                                   '--support_sizes'] + [str(s) for s in args.support_sizes] + [
                                   '--speaker_adapt_modes'] + args.speaker_adapt_modes + [
                                   '--save_dir', save_dir]
                if run_one(cond, save_dir): ok += 1
                else: fail += 1

    print(f'\nDone: {ok} OK, {fail} FAIL')


if __name__ == '__main__':
    main()
