#!/usr/bin/env python3
"""Inventory of formal_gpu_v1 runs: check what files exist in each mode/seed directory."""
import os, sys, csv, json, argparse, glob as globmod


def parse_log_best(log_path):
    """Extract best_test_acc and its epoch from log.csv."""
    if not os.path.exists(log_path):
        return None, None, None
    best_acc, best_epoch, final_acc = None, None, None
    with open(log_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                acc = float(row.get('test_acc', float('nan')))
                best = float(row.get('best_test_acc', float('nan')))
                epoch = int(row.get('epoch', -1))
                if best_acc is None or best > best_acc:
                    best_acc = best
                if not row.get('best_test_acc') or float(row['best_test_acc']) >= best_acc - 1e-6:
                    best_epoch = epoch
                final_acc = acc
            except (ValueError, KeyError):
                continue
    return best_acc, best_epoch, final_acc


def parse_config(config_path):
    """Read config.json and return key fields."""
    if not os.path.exists(config_path):
        return {}
    with open(config_path) as f:
        cfg = json.load(f)
    return {
        'config_seed': cfg.get('seed'),
        'config_mask_type': cfg.get('mask_type'),
        'config_use_fast_weights': cfg.get('use_fast_weights'),
        'config_gamma_fw': cfg.get('gamma_fw'),
        'config_eta_fw': cfg.get('eta_fw'),
        'config_device': cfg.get('device'),
        'config_eval_subset': cfg.get('eval_subset'),
        'config_epochs': cfg.get('epochs'),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_root', type=str, default='results_shd/formal_gpu_v1')
    parser.add_argument('--out_csv', type=str, default='results_shd/clean_recheck_v1/formal_run_inventory.csv')
    args = parser.parse_args()

    root = args.checkpoint_root
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    rows = []
    for mode in sorted(os.listdir(root)):
        mode_dir = os.path.join(root, mode)
        if not os.path.isdir(mode_dir) or mode.startswith('_'):
            continue
        for seed_dir in sorted(os.listdir(mode_dir)):
            sd = os.path.join(mode_dir, seed_dir)
            if not os.path.isdir(sd):
                continue
            seed = seed_dir.replace('seed', '')
            try:
                seed = int(seed)
            except ValueError:
                continue

            row = {
                'mode': mode, 'seed': seed, 'save_dir': sd,
                'has_log_csv': os.path.exists(os.path.join(sd, 'log.csv')),
                'has_config_json': os.path.exists(os.path.join(sd, 'config.json')),
                'has_best_checkpoint': False, 'best_checkpoint_path': '',
                'has_last_checkpoint': False, 'last_checkpoint_path': '',
                'has_mask_info': os.path.exists(os.path.join(sd, 'mask_info.json')),
                'has_fast_diag': os.path.exists(os.path.join(sd, 'fast_diag.csv')),
                'has_checkpoint_info': os.path.exists(os.path.join(sd, 'checkpoint_info.json')),
                'logged_best_acc': '', 'logged_best_epoch': '', 'logged_final_acc': '',
                'config_seed': '', 'config_mask_type': '', 'config_use_fast_weights': '',
                'config_gamma_fw': '', 'config_eta_fw': '', 'config_device': '',
                'config_eval_subset': '', 'notes': '',
            }

            # Check for checkpoint files
            for ckpt_name in ['model_best.pth', 'model_final.pth', 'best_model.pth',
                              'checkpoint_best.pth', 'model_last.pth']:
                ckpt_path = os.path.join(sd, ckpt_name)
                if os.path.exists(ckpt_path):
                    if 'best' in ckpt_name or 'model_best' in ckpt_name:
                        row['has_best_checkpoint'] = True
                        row['best_checkpoint_path'] = ckpt_path
                    row['has_last_checkpoint'] = True
                    row['last_checkpoint_path'] = row['last_checkpoint_path'] or ckpt_path

            # Also check for model_final.pth as last
            final_path = os.path.join(sd, 'model_final.pth')
            if os.path.exists(final_path):
                row['has_last_checkpoint'] = True
                if not row['last_checkpoint_path']:
                    row['last_checkpoint_path'] = final_path

            # Parse log
            log_path = os.path.join(sd, 'log.csv')
            best_acc, best_epoch, final_acc = parse_log_best(log_path)
            if best_acc is not None:
                row['logged_best_acc'] = f'{best_acc:.4f}'
            if best_epoch is not None:
                row['logged_best_epoch'] = str(best_epoch)
            if final_acc is not None:
                row['logged_final_acc'] = f'{final_acc:.4f}'

            # Parse config
            cfgs = parse_config(os.path.join(sd, 'config.json'))
            for k, v in cfgs.items():
                row_key = k.replace('config_', 'config_')
                if row_key in row:
                    row[row_key] = str(v) if v is not None else ''

            # Notes
            notes = []
            if not row['has_best_checkpoint'] and not row['has_last_checkpoint']:
                notes.append('NO_CHECKPOINT_FOUND')
            if row['has_best_checkpoint'] and not row['has_mask_info']:
                notes.append('no_mask_info')
            if row['config_use_fast_weights'] == '1' and not row['has_fast_diag']:
                notes.append('no_fast_diag')
            row['notes'] = '; '.join(notes)

            rows.append(row)

    # Write CSV
    fields = ['mode', 'seed', 'save_dir', 'has_log_csv', 'has_config_json',
              'has_best_checkpoint', 'best_checkpoint_path',
              'has_last_checkpoint', 'last_checkpoint_path',
              'has_mask_info', 'has_fast_diag', 'has_checkpoint_info',
              'logged_best_acc', 'logged_best_epoch', 'logged_final_acc',
              'config_seed', 'config_mask_type', 'config_use_fast_weights',
              'config_gamma_fw', 'config_eta_fw', 'config_device',
              'config_eval_subset', 'notes']
    with open(args.out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f'Inventory written to {args.out_csv}')
    for r in rows:
        print(f"  {r['mode']:30s} seed={r['seed']} best_ckpt={r['has_best_checkpoint']} "
              f"last_ckpt={r['has_last_checkpoint']} best_acc={r['logged_best_acc']} "
              f"notes={r['notes']}")


if __name__ == '__main__':
    main()
