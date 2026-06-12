#!/usr/bin/env python3
"""Batch runner for evaluate_shd_robustness_consistent.py."""
import os, sys, subprocess, argparse, csv, time, shlex


def check_completed(save_dir):
    rf = os.path.join(save_dir, 'robustness_result.csv')
    return os.path.exists(rf)


def _safe_tag(tag):
    return ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in tag)


def run_eval(cmd, tag, log_root, timeout_seconds=0):
    """Run one eval subprocess with streamed-to-file logs and useful failure reasons."""
    os.makedirs(log_root, exist_ok=True)
    log_path = os.path.join(log_root, f'{_safe_tag(tag)}.log')
    env = os.environ.copy()
    env.setdefault('PYTHONUNBUFFERED', '1')
    env.setdefault('PYTHONHASHSEED', '0')
    # CPU formal eval launches many short-lived PyTorch processes. Keep BLAS thread
    # fanout bounded so failures are easier to reproduce and logs stay readable.
    env.setdefault('OMP_NUM_THREADS', '1')
    env.setdefault('MKL_NUM_THREADS', '1')
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    timeout = timeout_seconds if timeout_seconds and timeout_seconds > 0 else None

    print(f'  log: {log_path}', flush=True)
    start = time.time()
    with open(log_path, 'w') as f:
        f.write('CMD: ' + ' '.join(shlex.quote(x) for x in cmd) + '\n')
        f.write(f'START: {time.strftime("%Y-%m-%d %H:%M:%S")}\n\n')
        f.flush()
        try:
            result = subprocess.run(
                cmd, stdout=f, stderr=subprocess.STDOUT, text=True,
                env=env, timeout=timeout)
            rc = result.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            f.write(f'\nTIMEOUT after {timeout_seconds}s\n')
        elapsed = time.time() - start
        f.write(f'\nEND: {time.strftime("%Y-%m-%d %H:%M:%S")} elapsed={elapsed:.1f}s rc={rc}\n')

    reason = '' if rc == 0 else f'returncode={rc}; log={log_path}'
    return subprocess.CompletedProcess(cmd, rc, stderr=reason)


def write_failure(failed_file, failed_fields, mode, seed, experiment, condition, reason):
    with open(failed_file, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=failed_fields)
        if os.path.getsize(failed_file) == 0:
            w.writeheader()
        w.writerow({
            'mode': mode, 'seed': seed, 'experiment': experiment,
            'condition': condition, 'reason': reason,
        })


def clean_override_args(save_root, mode, seed):
    clean_csv = os.path.join(save_root, 'clean', mode, f'seed{seed}', 'robustness_result.csv')
    if not os.path.exists(clean_csv):
        return []
    try:
        with open(clean_csv) as f:
            row = next(csv.DictReader(f))
        return ['--clean_acc_reference_override', row['test_acc']]
    except (StopIteration, KeyError, OSError, csv.Error):
        return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_root', type=str, default='results_shd/clean_recheck_v1/train')
    parser.add_argument('--save_root', type=str, default='results_shd/robustness_recheck_v1')
    parser.add_argument('--test_dir', type=str,
                        default=os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/test_1ms'))
    parser.add_argument('--subset_json', type=str, required=True)
    parser.add_argument('--modes', type=str, nargs='+', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--reset_fast_state', type=str, default='per_utterance')
    parser.add_argument('--experiments', type=str, nargs='+', default=['clean', 'noise', 'speed'])
    parser.add_argument('--noise_types', type=str, nargs='*', default=['drop', 'jitter', 'channel_dropout', 'insert_by_count', 'mixed'])
    parser.add_argument('--drop_probs', type=float, nargs='*', default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument('--jitter_bins_list', type=int, nargs='*', default=[1, 2, 5, 10])
    parser.add_argument('--channel_dropout_probs', type=float, nargs='*', default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument('--insert_ratios', type=float, nargs='*', default=[0.10, 0.20, 0.50, 1.00])
    parser.add_argument('--speed_factors', type=float, nargs='*', default=[0.70, 0.85, 1.00, 1.15, 1.30])
    parser.add_argument('--skip_completed', type=int, default=1)
    parser.add_argument('--log_fast_diag', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--timeout_seconds', type=int, default=0,
                        help='Per-condition timeout. 0 disables timeout.')
    parser.add_argument('--run_log_root', type=str, default='',
                        help='Directory for per-condition subprocess logs.')
    parser.add_argument('--script', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            'evaluate_shd_robustness_consistent.py'))
    args = parser.parse_args()

    os.makedirs(args.save_root, exist_ok=True)
    run_log_root = args.run_log_root or os.path.join(args.save_root, '_run_logs')
    failed_file = os.path.join(args.save_root, 'failed_robustness_runs.csv')
    failed_fields = ['mode', 'seed', 'experiment', 'condition', 'reason']
    with open(failed_file, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=failed_fields).writeheader()

    total_tasks = 0
    completed_tasks = 0
    failed_tasks = 0

    for mode in args.modes:
        for seed in args.seeds:
            checkpoint_dir = os.path.join(args.checkpoint_root, mode, f'seed{seed}')
            if not os.path.isdir(checkpoint_dir):
                print(f'SKIP {mode}/seed{seed}: checkpoint_dir not found')
                with open(failed_file, 'a', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=failed_fields)
                    if os.path.getsize(failed_file) == 0: w.writeheader()
                    w.writerow({'mode': mode, 'seed': seed, 'experiment': 'ALL',
                                'condition': '', 'reason': 'checkpoint_dir_not_found'})
                failed_tasks += 1
                continue

            # Verify checkpoint has model_best.pth or model_final.pth
            has_ckpt = os.path.exists(os.path.join(checkpoint_dir, 'model_best.pth')) or \
                       os.path.exists(os.path.join(checkpoint_dir, 'model_final.pth'))
            if not has_ckpt:
                print(f'SKIP {mode}/seed{seed}: no checkpoint file')
                with open(failed_file, 'a', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=failed_fields)
                    if os.path.getsize(failed_file) == 0: w.writeheader()
                    w.writerow({'mode': mode, 'seed': seed, 'experiment': 'ALL',
                                'condition': '', 'reason': 'no_checkpoint_file'})
                failed_tasks += 1
                continue

            # ---- Clean eval ----
            if 'clean' in args.experiments:
                save_dir = os.path.join(args.save_root, 'clean', mode, f'seed{seed}')
                total_tasks += 1
                if args.skip_completed and check_completed(save_dir):
                    print(f'SKIP clean/{mode}/seed{seed}: already done')
                    completed_tasks += 1
                else:
                    os.makedirs(save_dir, exist_ok=True)
                    cmd = [
                        sys.executable, args.script,
                        '--checkpoint_dir', checkpoint_dir, '--mode', mode,
                        '--seed', str(seed), '--test_dir', args.test_dir,
                        '--subset_json', args.subset_json, '--save_dir', save_dir,
                        '--device', args.device, '--gpu_id', str(args.gpu_id),
                        '--batch_size', str(args.batch_size),
                        '--reset_fast_state', args.reset_fast_state,
                        '--perturbation', 'clean', '--log_fast_diag', str(args.log_fast_diag),
                        '--deterministic', '1', '--num_workers', str(args.num_workers),
                    ]
                    print(f'RUN: clean/{mode}/seed{seed}')
                    result = run_eval(
                        cmd, f'clean_{mode}_seed{seed}', run_log_root,
                        args.timeout_seconds)
                    if result.returncode == 0:
                        completed_tasks += 1
                    else:
                        print(f'ERROR: {result.stderr[-500:]}')
                        with open(failed_file, 'a', newline='') as f:
                            w = csv.DictWriter(f, fieldnames=failed_fields)
                            if os.path.getsize(failed_file) == 0: w.writeheader()
                            w.writerow({'mode': mode, 'seed': seed, 'experiment': 'clean',
                                        'condition': '', 'reason': result.stderr[-200:]})
                        failed_tasks += 1

            # ---- Noise eval ----
            if 'noise' in args.experiments:
                for nt in args.noise_types:
                    if nt == 'drop':
                        for dp in args.drop_probs:
                            cond = f'drop_{dp}'
                            save_dir = os.path.join(args.save_root, 'noise', cond, mode, f'seed{seed}')
                            total_tasks += 1
                            if args.skip_completed and check_completed(save_dir):
                                print(f'SKIP noise/{cond}/{mode}/seed{seed}: done')
                                completed_tasks += 1
                                continue
                            os.makedirs(save_dir, exist_ok=True)
                            cmd = [sys.executable, args.script,
                                   '--checkpoint_dir', checkpoint_dir, '--mode', mode,
                                   '--seed', str(seed), '--test_dir', args.test_dir,
                                   '--subset_json', args.subset_json, '--save_dir', save_dir,
                                   '--device', args.device, '--gpu_id', str(args.gpu_id),
                                   '--batch_size', str(args.batch_size),
                                   '--reset_fast_state', args.reset_fast_state,
                                   '--perturbation', 'noise', '--noise_type', 'drop',
                                   '--drop_prob', str(dp),
                                   '--log_fast_diag', str(args.log_fast_diag),
                            '--deterministic', '1', '--num_workers', str(args.num_workers)]
                            cmd += clean_override_args(args.save_root, mode, seed)
                            print(f'RUN: noise/{cond}/{mode}/seed{seed}')
                            result = run_eval(
                                cmd, f'noise_{cond}_{mode}_seed{seed}', run_log_root,
                                args.timeout_seconds)
                            if result.returncode == 0: completed_tasks += 1
                            else:
                                print(f'ERROR: {result.stderr[-300:]}')
                                with open(failed_file, 'a', newline='') as f:
                                    w = csv.DictWriter(f, fieldnames=failed_fields)
                                    if os.path.getsize(failed_file) == 0: w.writeheader()
                                    w.writerow({'mode': mode, 'seed': seed, 'experiment': f'noise_{nt}',
                                                'condition': cond, 'reason': result.stderr[-200:]})
                                failed_tasks += 1

                    elif nt == 'jitter':
                        for jb in args.jitter_bins_list:
                            cond = f'jitter_{jb}'
                            save_dir = os.path.join(args.save_root, 'noise', cond, mode, f'seed{seed}')
                            total_tasks += 1
                            if args.skip_completed and check_completed(save_dir):
                                print(f'SKIP noise/{cond}/{mode}/seed{seed}: done')
                                completed_tasks += 1
                                continue
                            os.makedirs(save_dir, exist_ok=True)
                            cmd = [sys.executable, args.script,
                                   '--checkpoint_dir', checkpoint_dir, '--mode', mode,
                                   '--seed', str(seed), '--test_dir', args.test_dir,
                                   '--subset_json', args.subset_json, '--save_dir', save_dir,
                                   '--device', args.device, '--gpu_id', str(args.gpu_id),
                                   '--batch_size', str(args.batch_size),
                                   '--reset_fast_state', args.reset_fast_state,
                                   '--perturbation', 'noise', '--noise_type', 'jitter',
                                   '--jitter_bins', str(jb),
                                   '--log_fast_diag', str(args.log_fast_diag),
                            '--deterministic', '1', '--num_workers', str(args.num_workers)]
                            cmd += clean_override_args(args.save_root, mode, seed)
                            print(f'RUN: noise/{cond}/{mode}/seed{seed}')
                            result = run_eval(
                                cmd, f'noise_{cond}_{mode}_seed{seed}', run_log_root,
                                args.timeout_seconds)
                            if result.returncode == 0: completed_tasks += 1
                            else:
                                print(f'ERROR: {result.stderr[-300:]}')
                                write_failure(failed_file, failed_fields, mode, seed,
                                              f'noise_{nt}', cond, result.stderr[-200:])
                                failed_tasks += 1

                    elif nt == 'channel_dropout':
                        for cp in args.channel_dropout_probs:
                            cond = f'channel_dropout_{cp}'
                            save_dir = os.path.join(args.save_root, 'noise', cond, mode, f'seed{seed}')
                            total_tasks += 1
                            if args.skip_completed and check_completed(save_dir):
                                print(f'SKIP noise/{cond}/{mode}/seed{seed}: done')
                                completed_tasks += 1
                                continue
                            os.makedirs(save_dir, exist_ok=True)
                            cmd = [sys.executable, args.script,
                                   '--checkpoint_dir', checkpoint_dir, '--mode', mode,
                                   '--seed', str(seed), '--test_dir', args.test_dir,
                                   '--subset_json', args.subset_json, '--save_dir', save_dir,
                                   '--device', args.device, '--gpu_id', str(args.gpu_id),
                                   '--batch_size', str(args.batch_size),
                                   '--reset_fast_state', args.reset_fast_state,
                                   '--perturbation', 'noise', '--noise_type', 'channel_dropout',
                                   '--channel_dropout_prob', str(cp),
                                   '--log_fast_diag', str(args.log_fast_diag),
                            '--deterministic', '1', '--num_workers', str(args.num_workers)]
                            cmd += clean_override_args(args.save_root, mode, seed)
                            print(f'RUN: noise/{cond}/{mode}/seed{seed}')
                            result = run_eval(
                                cmd, f'noise_{cond}_{mode}_seed{seed}', run_log_root,
                                args.timeout_seconds)
                            if result.returncode == 0: completed_tasks += 1
                            else:
                                print(f'ERROR: {result.stderr[-300:]}')
                                write_failure(failed_file, failed_fields, mode, seed,
                                              f'noise_{nt}', cond, result.stderr[-200:])
                                failed_tasks += 1

                    elif nt == 'insert_by_count':
                        for ir in args.insert_ratios:
                            cond = f'insert_by_count_{ir}'
                            save_dir = os.path.join(args.save_root, 'noise', cond, mode, f'seed{seed}')
                            total_tasks += 1
                            if args.skip_completed and check_completed(save_dir):
                                print(f'SKIP noise/{cond}/{mode}/seed{seed}: done')
                                completed_tasks += 1
                                continue
                            os.makedirs(save_dir, exist_ok=True)
                            cmd = [sys.executable, args.script,
                                   '--checkpoint_dir', checkpoint_dir, '--mode', mode,
                                   '--seed', str(seed), '--test_dir', args.test_dir,
                                   '--subset_json', args.subset_json, '--save_dir', save_dir,
                                   '--device', args.device, '--gpu_id', str(args.gpu_id),
                                   '--batch_size', str(args.batch_size),
                                   '--reset_fast_state', args.reset_fast_state,
                                   '--perturbation', 'noise', '--noise_type', 'insert_by_count',
                                   '--insert_ratio', str(ir),
                                   '--log_fast_diag', str(args.log_fast_diag),
                            '--deterministic', '1', '--num_workers', str(args.num_workers)]
                            cmd += clean_override_args(args.save_root, mode, seed)
                            print(f'RUN: noise/{cond}/{mode}/seed{seed}')
                            result = run_eval(
                                cmd, f'noise_{cond}_{mode}_seed{seed}', run_log_root,
                                args.timeout_seconds)
                            if result.returncode == 0: completed_tasks += 1
                            else:
                                print(f'ERROR: {result.stderr[-300:]}')
                                write_failure(failed_file, failed_fields, mode, seed,
                                              f'noise_{nt}', cond, result.stderr[-200:])
                                failed_tasks += 1

                    elif nt == 'mixed':
                        cond = f'mixed_d{args.drop_probs[0]}_j{args.jitter_bins_list[0]}_i{args.insert_ratios[0]}'
                        save_dir = os.path.join(args.save_root, 'noise', cond, mode, f'seed{seed}')
                        total_tasks += 1
                        if args.skip_completed and check_completed(save_dir):
                            print(f'SKIP noise/{cond}/{mode}/seed{seed}: done')
                            completed_tasks += 1
                            continue
                        os.makedirs(save_dir, exist_ok=True)
                        cmd = [sys.executable, args.script,
                               '--checkpoint_dir', checkpoint_dir, '--mode', mode,
                               '--seed', str(seed), '--test_dir', args.test_dir,
                               '--subset_json', args.subset_json, '--save_dir', save_dir,
                               '--device', args.device, '--gpu_id', str(args.gpu_id),
                               '--batch_size', str(args.batch_size),
                               '--reset_fast_state', args.reset_fast_state,
                               '--perturbation', 'noise', '--noise_type', 'mixed',
                               '--drop_prob', str(args.drop_probs[0]),
                               '--jitter_bins', str(args.jitter_bins_list[0]),
                               '--insert_ratio', str(args.insert_ratios[0]),
                               '--log_fast_diag', str(args.log_fast_diag),
                               '--deterministic', '1', '--num_workers', str(args.num_workers)]
                        cmd += clean_override_args(args.save_root, mode, seed)
                        print(f'RUN: noise/{cond}/{mode}/seed{seed}')
                        result = run_eval(
                            cmd, f'noise_{cond}_{mode}_seed{seed}', run_log_root,
                            args.timeout_seconds)
                        if result.returncode == 0: completed_tasks += 1
                        else:
                            print(f'ERROR: {result.stderr[-300:]}')
                            write_failure(failed_file, failed_fields, mode, seed,
                                          f'noise_{nt}', cond, result.stderr[-200:])
                            failed_tasks += 1

            # ---- Speed eval ----
            if 'speed' in args.experiments:
                for sf in args.speed_factors:
                    cond = f'speed_{sf}'
                    save_dir = os.path.join(args.save_root, 'speed', cond, mode, f'seed{seed}')
                    total_tasks += 1
                    if args.skip_completed and check_completed(save_dir):
                        print(f'SKIP speed/{cond}/{mode}/seed{seed}: done')
                        completed_tasks += 1
                        continue
                    os.makedirs(save_dir, exist_ok=True)
                    cmd = [sys.executable, args.script,
                           '--checkpoint_dir', checkpoint_dir, '--mode', mode,
                           '--seed', str(seed), '--test_dir', args.test_dir,
                           '--subset_json', args.subset_json, '--save_dir', save_dir,
                           '--device', args.device, '--gpu_id', str(args.gpu_id),
                           '--batch_size', str(args.batch_size),
                           '--reset_fast_state', args.reset_fast_state,
                           '--perturbation', 'speed', '--speed_factor', str(sf),
                           '--log_fast_diag', str(args.log_fast_diag),
                           '--deterministic', '1', '--num_workers', str(args.num_workers)]
                    cmd += clean_override_args(args.save_root, mode, seed)
                    print(f'RUN: speed/{cond}/{mode}/seed{seed}')
                    result = run_eval(
                        cmd, f'speed_{cond}_{mode}_seed{seed}', run_log_root,
                        args.timeout_seconds)
                    if result.returncode == 0: completed_tasks += 1
                    else:
                        print(f'ERROR: {result.stderr[-300:]}')
                        with open(failed_file, 'a', newline='') as f:
                            w = csv.DictWriter(f, fieldnames=failed_fields)
                            if os.path.getsize(failed_file) == 0: w.writeheader()
                            w.writerow({'mode': mode, 'seed': seed, 'experiment': f'speed_{sf}',
                                        'condition': cond, 'reason': result.stderr[-200:]})
                        failed_tasks += 1

    print(f'\n=== SUMMARY ===')
    print(f'Total: {total_tasks}, Completed: {completed_tasks}, Failed: {failed_tasks}')
    print('ALL DONE')


if __name__ == '__main__':
    main()
