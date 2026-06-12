#!/usr/bin/env python3
"""Train one mode, then run noise eval. Simple and reliable."""
import os, sys, csv, time, argparse
import torch, numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

# Import the reliable training function
from main_dense_fastslow import parse_args, train, evaluate, SHDModel, SHDDataset, collate_variable_length
from eval_simple import eval_acc, NoisyDS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode_name', type=str, default='baseline')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--use_fast_weights', type=int, default=1)
    parser.add_argument('--gamma_fw', type=float, default=0.1)
    parser.add_argument('--eta_fw', type=float, default=0.001)
    parser.add_argument('--mask_type', type=str, default='random')
    parser.add_argument('--disable_fast_update', type=int, default=0)
    parser.add_argument('--save_root', type=str, default='results_shd/robustness_v1')
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu_id}')
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False

    train_dir = os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/train_1ms')
    test_dir = os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/test_1ms')
    train_save = f'{args.save_root}/train/{args.mode_name}/seed{args.seed}'
    ckpt_path = f'{train_save}/model_final.pth'

    # ---- TRAIN (if needed) ----
    if not os.path.exists(ckpt_path):
        print(f'Training {args.mode_name}...')
        sys.argv = ['train',
            '--epochs', str(args.epochs), '--seed', str(args.seed),
            '--batch_size', str(args.batch_size), '--device', 'cuda',
            '--gpu_id', str(args.gpu_id), '--deterministic', '1',
            '--log_gpu_memory', '0', '--log_fast_diag', '0',
            '--eval_subset', '500', '--overwrite', '1',
            '--use_fast_weights', str(args.use_fast_weights),
            '--gamma_fw', str(args.gamma_fw), '--eta_fw', str(args.eta_fw),
            '--mask_type', args.mask_type,
            '--disable_fast_update', str(args.disable_fast_update),
            '--train_dir', train_dir, '--test_dir', test_dir,
            '--save_dir', train_save]
        train_args = parse_args()
        train(train_args)
        print(f'Trained and saved: {ckpt_path}')
        print('RELAUNCH for eval (fresh CUDA state)')
        sys.exit(0)  # Exit cleanly, let caller relaunch for eval

    # ---- EVAL (fresh process, clean CUDA state) ----
    print(f'Loading model for eval from {ckpt_path}...')
    torch.cuda.empty_cache()
    model = SHDModel(
        device=device, use_fast_weights=bool(args.use_fast_weights),
        gamma_fw=args.gamma_fw, eta_fw=args.eta_fw, lambda_fw=0.95,
        rho_pre=0.9, rho_post=0.9, fast_clip=1.0,
        disable_fast_update=bool(args.disable_fast_update), mask_type=args.mask_type)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.to(device); model.eval()
    test_ds = SHDDataset(test_dir)

    from torch.utils.data import DataLoader
    clean_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
    clean_acc = eval_acc(model, clean_loader, device)
    print(f'Clean acc: {clean_acc:.4f}')

    # Noise
    for nt, nl in [('drop',0.10),('insert',0.002),('jitter',2),('channel_dropout',0.10)]:
        nds = NoisyDS(test_ds, nt, nl, args.seed)
        nloader = DataLoader(nds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
        nacc = eval_acc(model, nloader, device)
        sd = f'{args.save_root}/noise/{args.mode_name}/seed{args.seed}/{nt}_{nl}'
        os.makedirs(sd, exist_ok=True)
        with open(f'{sd}/robustness_result.csv','w',newline='') as f:
            w = csv.DictWriter(f, fieldnames=['noise_type','noise_level','test_acc','clean_acc','acc_drop'])
            w.writeheader(); w.writerow({'noise_type':nt,'noise_level':nl,'test_acc':nacc,'clean_acc':clean_acc,'acc_drop':clean_acc-nacc})
        print(f'  {nt} {nl}: clean={clean_acc:.4f} noisy={nacc:.4f} drop={clean_acc-nacc:.4f}')

    # Speed
    from eval_simple import SpeedDS
    for sf in [0.85, 1.00, 1.15]:
        sds = SpeedDS(test_ds, sf)
        sloader = DataLoader(sds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
        sacc = eval_acc(model, sloader, device)
        sd = f'{args.save_root}/speed/{args.mode_name}/seed{args.seed}/speed_{sf}'
        os.makedirs(sd, exist_ok=True)
        with open(f'{sd}/robustness_result.csv','w',newline='') as f:
            w = csv.DictWriter(f, fieldnames=['speed_factor','test_acc','clean_acc','acc_drop'])
            w.writeheader(); w.writerow({'speed_factor':sf,'test_acc':sacc,'clean_acc':clean_acc,'acc_drop':clean_acc-sacc})
        print(f'  speed {sf}: clean={clean_acc:.4f} speed={sacc:.4f} drop={clean_acc-sacc:.4f}')

    print(f'DONE {args.mode_name}')

if __name__ == '__main__':
    main()
