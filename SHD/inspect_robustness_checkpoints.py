#!/usr/bin/env python3
"""Checkpoint inventory for robustness recheck. Verifies checkpoint usability."""
import os, sys, csv, json, argparse, hashlib, torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_root', type=str, default='results_shd/clean_recheck_v1/train')
    parser.add_argument('--out_csv', type=str, default='results_shd/robustness_recheck_v1/checkpoint_inventory.csv')
    parser.add_argument('--modes', type=str, nargs='*', default=None)
    parser.add_argument('--seeds', type=int, nargs='*', default=[0])
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    if args.modes is None:
        args.modes = sorted([d for d in os.listdir(args.checkpoint_root)
                            if os.path.isdir(os.path.join(args.checkpoint_root, d))])

    rows = []
    for mode in args.modes:
        for seed in args.seeds:
            ckpt_dir = os.path.join(args.checkpoint_root, mode, f'seed{seed}')
            row = {
                'mode': mode, 'seed': seed, 'checkpoint_dir': ckpt_dir,
                'has_model_best': False, 'checkpoint_path': '',
                'has_config_json': False, 'mask_in_state_dict': False,
                'mask_md5': '', 'mask_source': '', 'checkpoint_usable': False,
                'notes': '',
            }

            if not os.path.isdir(ckpt_dir):
                row['notes'] = 'DIR_NOT_FOUND'
                rows.append(row)
                continue

            row['has_config_json'] = os.path.exists(os.path.join(ckpt_dir, 'config.json'))

            ckpt_path = None
            for candidate in ['model_best.pth', 'model_final.pth']:
                p = os.path.join(ckpt_dir, candidate)
                if os.path.exists(p):
                    ckpt_path = p
                    row['checkpoint_path'] = p
                    break

            if ckpt_path is None:
                row['notes'] = 'NO_CHECKPOINT'
                rows.append(row)
                continue

            row['has_model_best'] = 'model_best' in ckpt_path

            # Check mask in state_dict
            try:
                state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                mask_in = 'dense_1.mask' in state
                row['mask_in_state_dict'] = mask_in
                if mask_in:
                    m = state['dense_1.mask']
                    row['mask_md5'] = hashlib.md5(m.cpu().numpy().tobytes()).hexdigest()
                    row['mask_source'] = 'checkpoint_buffer'
                    row['checkpoint_usable'] = True
                else:
                    row['mask_source'] = 'missing'
                    row['notes'] = 'MASK_NOT_IN_CHECKPOINT'
            except Exception as e:
                row['notes'] = f'LOAD_ERROR: {str(e)[:100]}'

            rows.append(row)

    fields = ['mode', 'seed', 'checkpoint_dir', 'has_model_best', 'checkpoint_path',
              'has_config_json', 'mask_in_state_dict', 'mask_md5', 'mask_source',
              'checkpoint_usable', 'notes']
    with open(args.out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f'Inventory written to {args.out_csv}')
    for r in rows:
        usable = 'USABLE' if r['checkpoint_usable'] else 'UNUSABLE'
        print(f"  {r['mode']:30s} seed={r['seed']} {usable:8s} mask={r['mask_source']:20s} "
              f"md5={r['mask_md5'][:12] if r['mask_md5'] else 'N/A'} notes={r['notes']}")


if __name__ == '__main__':
    main()
