#!/usr/bin/env python3
"""Train once, then evaluate all robustness conditions for one mode."""
import os, sys, csv, json, time, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import defaultdict

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, '..', 'multitimescale_xor'))
from SNN_layers.spike_dense import readout_integrator_test
from spike_dense_fastslow_shd import spike_dense_fastslow_shd
from evaluate_shd_robustness import (SHDDataset, SHDModel, collate_variable_length,
    apply_noise, apply_speed, train_model, evaluate_with_diag, load_speaker_map, _eval_files)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=20); p.add_argument('--lr', type=float, default=1e-2)
    p.add_argument('--batch_size', type=int, default=32); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--branch', type=int, default=4); p.add_argument('--mode', type=str, default='fastslow_default')
    p.add_argument('--use_fast_weights', type=int, default=1)
    p.add_argument('--gamma_fw', type=float, default=0.1); p.add_argument('--eta_fw', type=float, default=0.001)
    p.add_argument('--lambda_fw', type=float, default=0.95)
    p.add_argument('--rho_pre', type=float, default=0.9); p.add_argument('--rho_post', type=float, default=0.9)
    p.add_argument('--fast_clip', type=float, default=1.0)
    p.add_argument('--disable_fast_update', type=int, default=0)
    p.add_argument('--mask_type', type=str, default='random')
    p.add_argument('--gpu_id', type=int, default=0)
    p.add_argument('--train_dir', type=str, default=os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/train_1ms'))
    p.add_argument('--test_dir', type=str, default=os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/test_1ms'))
    p.add_argument('--save_root', type=str, default='results_shd/robustness_v1')
    p.add_argument('--skip_train', type=int, default=0)
    p.add_argument('--skip_noise', type=int, default=0)
    p.add_argument('--skip_speed', type=int, default=0)
    p.add_argument('--skip_speaker', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(f'cuda:{args.gpu_id}')
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    print(f'Mode: {args.mode}, Seed: {args.seed}')

    ckpt_path = f'/tmp/shd_ckpt_{args.mode}_s{args.seed}.pth'

    # ---- TRAIN ----
    args.save_dir = f'/tmp/shd_train_{args.mode}'  # needed by train_model
    if not args.skip_train or not os.path.exists(ckpt_path):
        print('Training...')
        model = train_model(args, device)
        torch.save(model.state_dict(), ckpt_path)
    else:
        print('Loading checkpoint...')
        model = SHDModel(
            device=device, use_fast_weights=bool(args.use_fast_weights),
            gamma_fw=args.gamma_fw, eta_fw=args.eta_fw, lambda_fw=args.lambda_fw,
            rho_pre=args.rho_pre, rho_post=args.rho_post, fast_clip=args.fast_clip,
            disable_fast_update=bool(args.disable_fast_update), mask_type=args.mask_type)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.to(device)

    test_ds = SHDDataset(os.path.expanduser(args.test_dir))
    clean_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_variable_length)

    # ---- CLEAN ----
    print('Clean eval...')
    os.makedirs(f'{args.save_root}/clean/{args.mode}/seed{args.seed}', exist_ok=True)
    clean_acc, _ = evaluate_with_diag(model, clean_loader, device, collect_diag=False)
    with open(f'{args.save_root}/clean/{args.mode}/seed{args.seed}/robustness_result.csv','w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=['perturbation','test_acc','clean_acc','acc_drop'])
        w.writeheader(); w.writerow({'perturbation':'clean','test_acc':clean_acc,'clean_acc':clean_acc,'acc_drop':0})
    print(f'  Clean: {clean_acc:.4f}')

    # ---- NOISE ----
    if not args.skip_noise:
        noise_configs = [
            ('drop', [0.05, 0.10, 0.20, 0.30]),
            ('insert', [0.001, 0.002, 0.005, 0.01]),
            ('jitter', [1, 2, 5, 10]),
            ('channel_dropout', [0.05, 0.10, 0.20]),
            ('mixed', [0]),
        ]
        for nt, levels in noise_configs:
            for nl in levels:
                save_dir = f'{args.save_root}/noise/{args.mode}/seed{args.seed}/{nt}_{nl}'
                if os.path.exists(f'{save_dir}/robustness_result.csv'):
                    print(f'  [SKIP] noise {nt} {nl}'); continue
                os.makedirs(save_dir, exist_ok=True)
                noisy_ds = NoisyDataset2(test_ds, nt, nl, seed=args.seed)
                loader = DataLoader(noisy_ds, batch_size=args.batch_size, shuffle=False,
                                    collate_fn=collate_variable_length)
                acc, diag = evaluate_with_diag(model, loader, device, collect_diag=True)
                with open(f'{save_dir}/robustness_result.csv','w',newline='') as f:
                    w = csv.DictWriter(f, fieldnames=['perturbation','noise_type','noise_level','test_acc','clean_acc','acc_drop'])
                    w.writeheader(); w.writerow({'perturbation':'noise','noise_type':nt,'noise_level':nl,'test_acc':acc,'clean_acc':clean_acc,'acc_drop':clean_acc-acc})
                print(f'  noise {nt} {nl}: {acc:.4f} (drop {clean_acc-acc:.4f})')

    # ---- SPEED ----
    if not args.skip_speed:
        for sf in [0.70, 0.85, 1.00, 1.15, 1.30]:
            save_dir = f'{args.save_root}/speed/{args.mode}/seed{args.seed}/speed_{sf}'
            if os.path.exists(f'{save_dir}/robustness_result.csv'):
                print(f'  [SKIP] speed {sf}'); continue
            os.makedirs(save_dir, exist_ok=True)
            speed_ds = SpeedDataset2(test_ds, sf)
            loader = DataLoader(speed_ds, batch_size=args.batch_size, shuffle=False,
                                collate_fn=collate_variable_length)
            acc, diag = evaluate_with_diag(model, loader, device, collect_diag=True)
            with open(f'{save_dir}/robustness_result.csv','w',newline='') as f:
                w = csv.DictWriter(f, fieldnames=['perturbation','speed_factor','test_acc','clean_acc','acc_drop'])
                w.writeheader(); w.writerow({'perturbation':'speed','speed_factor':sf,'test_acc':acc,'clean_acc':clean_acc,'acc_drop':clean_acc-acc})
            print(f'  speed {sf}: {acc:.4f} (drop {clean_acc-acc:.4f})')

    # ---- SPEAKER ADAPTATION ----
    if not args.skip_speaker:
        spk_map = load_speaker_map(
            os.path.join(os.path.dirname(args.test_dir), 'shd_test.h5'), args.test_dir)
        spk_samples = defaultdict(list)
        for fname in sorted([os.path.join(args.test_dir, f) for f in os.listdir(args.test_dir) if f.endswith('.npy')]):
            spk = spk_map.get(fname, -1)
            if spk >= 0: spk_samples[spk].append(fname)
        print(f'Speakers: {len(spk_samples)}, avg samples: {np.mean([len(v) for v in spk_samples.values()]):.0f}')

        for ss in [0, 1, 3, 5, 10]:
            for am in ['reset_per_utterance', 'carry_within_speaker']:
                save_dir = f'{args.save_root}/speaker_adapt/{args.mode}/seed{args.seed}'
                os.makedirs(save_dir, exist_ok=True)
                res_file = f'{save_dir}/adapt_ss{ss}_{am}.csv'
                if os.path.exists(res_file):
                    print(f'  [SKIP] speaker ss={ss} {am}'); continue
                query_accs = []
                for spk_id, files in spk_samples.items():
                    if len(files) < ss + 1: continue
                    support_files = files[:ss]; query_files = files[ss:]
                    if am == 'reset_per_utterance':
                        q_acc = _eval_files(model, query_files, device, reset_each=True)
                    else:
                        _eval_files(model, support_files, device, reset_each=False, start_reset=True)
                        q_acc = _eval_files(model, query_files, device, reset_each=False, start_reset=False)
                    query_accs.append(q_acc)
                mean_acc = np.mean(query_accs) if query_accs else 0
                with open(res_file,'w',newline='') as f:
                    w = csv.DictWriter(f, fieldnames=['support_size','adapt_mode','query_acc','n_speakers'])
                    w.writeheader(); w.writerow({'support_size':ss,'adapt_mode':am,'query_acc':mean_acc,'n_speakers':len(query_accs)})
                print(f'  speaker ss={ss} {am}: {mean_acc:.4f}')

    print('DONE')


class NoisyDataset2(torch.utils.data.Dataset):
    def __init__(self, base_ds, noise_type, noise_level, seed=0):
        self.base = base_ds; self.noise_type = noise_type; self.noise_level = noise_level; self.seed = seed
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        return apply_noise(x, self.noise_type, self.noise_level, seed=self.seed + idx), y


class SpeedDataset2(torch.utils.data.Dataset):
    def __init__(self, base_ds, speed_factor):
        self.base = base_ds; self.sf = speed_factor
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        return apply_speed(x, self.sf), y


if __name__ == '__main__':
    main()
