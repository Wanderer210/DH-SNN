#!/usr/bin/env python3
"""Batch runner for evaluate_clean_consistent.py."""
import os, sys, subprocess, argparse, glob as globmod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_root', type=str, default='results_shd/formal_gpu_v1')
    parser.add_argument('--save_root', type=str, required=True)
    parser.add_argument('--test_dir', type=str, default=os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/test_1ms'))
    parser.add_argument('--subset_json', type=str, required=True)
    parser.add_argument('--modes', type=str, nargs='+', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--batches', type=int, nargs='*', default=None,
                        help='List of batch sizes to test (overrides --batch_size for sweep)')
    parser.add_argument('--reset_fast_state', type=str, default='per_utterance',
                        choices=['per_utterance', 'carry_all'])
    parser.add_argument('--reset_fast_states', type=str, nargs='*', default=None,
                        help='List of reset policies to test (overrides --reset_fast_state for sweep)')
    parser.add_argument('--skip_completed', type=int, default=1)
    parser.add_argument('--log_fast_diag', type=int, default=0)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--fallback_reconstruct_mask', type=int, default=0)
    parser.add_argument('--script', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                   'evaluate_clean_consistent.py'))
    args = parser.parse_args()

    # Resolve sweep parameters
    batch_sizes = args.batches if args.batches else [args.batch_size]
    reset_states = args.reset_fast_states if args.reset_fast_states else [args.reset_fast_state]
    failures = 0

    for mode in args.modes:
        for seed in args.seeds:
            checkpoint_dir = os.path.join(args.checkpoint_root, mode, f'seed{seed}')
            if not os.path.isdir(checkpoint_dir):
                print(f'SKIP {mode}/seed{seed}: checkpoint_dir not found: {checkpoint_dir}')
                continue

            for bs in batch_sizes:
                for rs in reset_states:
                    # Build save dir with batch & reset info
                    save_suffix = ''
                    if len(batch_sizes) > 1:
                        save_suffix += f'_bs{bs}'
                    if len(reset_states) > 1:
                        save_suffix += f'_{rs}'

                    save_dir = os.path.join(args.save_root, f'{mode}_seed{seed}{save_suffix}')

                    result_file = os.path.join(save_dir, 'clean_result.csv')
                    if args.skip_completed and os.path.exists(result_file):
                        print(f'SKIP {mode}/seed{seed} bs={bs} rs={rs}: already done')
                        continue

                    cmd = [
                        sys.executable, args.script,
                        '--checkpoint_dir', checkpoint_dir,
                        '--mode', mode,
                        '--seed', str(seed),
                        '--test_dir', args.test_dir,
                        '--subset_json', args.subset_json,
                        '--save_dir', save_dir,
                        '--device', args.device,
                        '--gpu_id', str(args.gpu_id),
                        '--batch_size', str(bs),
                        '--reset_fast_state', rs,
                        '--load_mask_from_checkpoint', '1',
                        '--fallback_reconstruct_mask', str(args.fallback_reconstruct_mask),
                        '--log_fast_diag', str(args.log_fast_diag),
                        '--deterministic', '1',
                        '--num_workers', str(args.num_workers),
                    ]

                    print(f'RUN: {" ".join(cmd)}')
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    print(result.stdout)
                    if result.returncode != 0:
                        print(f'ERROR: {result.stderr}')
                        failures += 1

    if failures:
        print(f'FAILED: {failures} clean eval run(s) failed')
        sys.exit(1)
    print('ALL DONE')


if __name__ == '__main__':
    main()
