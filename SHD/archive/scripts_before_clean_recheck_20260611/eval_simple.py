#!/usr/bin/env python3
"""Simple robustness eval: load trained model, apply noise, report accuracy."""
import os, sys, csv, argparse, numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import defaultdict

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, '..', 'multitimescale_xor'))
from main_dense_fastslow import SHDDataset, SHDModel, collate_variable_length
from evaluate_shd_robustness import (apply_noise, apply_speed, load_speaker_map, _eval_files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--mode', type=str, default='baseline')
    parser.add_argument('--use_fast_weights', type=int, default=1)
    parser.add_argument('--mask_type', type=str, default='random')
    parser.add_argument('--gamma_fw', type=float, default=0.1)
    parser.add_argument('--eta_fw', type=float, default=0.001)
    parser.add_argument('--disable_fast_update', type=int, default=0)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--test_dir', type=str, default=os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/test_1ms'))
    parser.add_argument('--save_dir', type=str, default='results_shd/robustness_v1')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu_id}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')
    # CRITICAL: must set seed before creating model so mask matches training
    torch.manual_seed(args.seed)
    import random; random.seed(args.seed)
    import numpy as np; np.random.seed(args.seed)

    # Load model
    model = SHDModel(
        device=device, use_fast_weights=bool(args.use_fast_weights),
        gamma_fw=args.gamma_fw, eta_fw=args.eta_fw, lambda_fw=0.95,
        rho_pre=0.9, rho_post=0.9, fast_clip=1.0,
        disable_fast_update=bool(args.disable_fast_update), mask_type=args.mask_type)
    state = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    torch.cuda.empty_cache()

    test_dir = os.path.expanduser(args.test_dir)
    test_ds = SHDDataset(test_dir)

    # ---- Noise eval ----
    noise_configs = [
        ('drop', 0.10), ('insert', 0.002), ('jitter', 2), ('channel_dropout', 0.10),
    ]

    for nt, nl in noise_configs:
        save_dir = f'{args.save_dir}/noise/{args.mode}/seed{args.seed}/{nt}_{nl}'
        os.makedirs(save_dir, exist_ok=True)
        rfile = f'{save_dir}/robustness_result.csv'
        if os.path.exists(rfile): continue

        # Clean
        clean_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
        clean_acc = eval_acc(model, clean_loader, device)

        # Noisy
        noisy_ds = NoisyDS(test_ds, nt, nl, args.seed)
        noisy_loader = DataLoader(noisy_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
        noisy_acc = eval_acc(model, noisy_loader, device)

        with open(rfile, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['perturbation','noise_type','noise_level','test_acc','clean_acc','acc_drop'])
            w.writeheader()
            w.writerow({'perturbation':'noise','noise_type':nt,'noise_level':nl,
                        'test_acc':noisy_acc,'clean_acc':clean_acc,'acc_drop':clean_acc-noisy_acc})
        print(f'{nt} {nl}: clean={clean_acc:.4f} noisy={noisy_acc:.4f} drop={clean_acc-noisy_acc:.4f}')

    # ---- Speed eval ----
    for sf in [0.70, 0.85, 1.00, 1.15, 1.30]:
        save_dir = f'{args.save_dir}/speed/{args.mode}/seed{args.seed}/speed_{sf}'
        os.makedirs(save_dir, exist_ok=True)
        rfile = f'{save_dir}/robustness_result.csv'
        if os.path.exists(rfile): continue

        speed_ds = SpeedDS(test_ds, sf)
        speed_loader = DataLoader(speed_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
        clean_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
        speed_acc = eval_acc(model, speed_loader, device)
        clean_acc = eval_acc(model, clean_loader, device)

        with open(rfile, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['perturbation','speed_factor','test_acc','clean_acc','acc_drop'])
            w.writeheader()
            w.writerow({'perturbation':'speed','speed_factor':sf,'test_acc':speed_acc,'clean_acc':clean_acc,'acc_drop':clean_acc-speed_acc})
        print(f'speed {sf}: clean={clean_acc:.4f} speed={speed_acc:.4f} drop={clean_acc-speed_acc:.4f}')

    # ---- Speaker adaptation ----
    spk_map = load_speaker_map(os.path.join(os.path.dirname(test_dir), 'shd_test.h5'), test_dir)
    spk_samples = defaultdict(list)
    for fname in sorted([os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith('.npy')]):
        spk = spk_map.get(fname, -1)
        if spk >= 0: spk_samples[spk].append(fname)

    for ss in [0, 3]:
        for am in ['reset_per_utterance', 'carry_within_speaker']:
            save_dir = f'{args.save_dir}/speaker_adapt/{args.mode}/seed{args.seed}'
            os.makedirs(save_dir, exist_ok=True)
            rfile = f'{save_dir}/adapt_ss{ss}_{am}.csv'
            if os.path.exists(rfile): continue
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
            with open(rfile,'w',newline='') as f:
                w = csv.DictWriter(f, fieldnames=['support_size','adapt_mode','query_acc','n_speakers'])
                w.writeheader(); w.writerow({'support_size':ss,'adapt_mode':am,'query_acc':mean_acc,'n_speakers':len(query_accs)})
            print(f'speaker ss={ss} {am}: {mean_acc:.4f}')

    print('ALL DONE')


def eval_acc(model, loader, device):
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            model.dense_1.apply_mask()
            B, T = x.shape[0], x.shape[1]
            model.dense_1.set_neuron_state(B); model.dense_2.set_neuron_state(B)
            output = torch.zeros(B, 20, device=device)
            for t in range(T):
                _, spike = model.dense_1.forward(x[:, t, :])
                mem = model.dense_2.forward(spike)
                if t > 10: output += F.softmax(mem, dim=1)
            _, pred = torch.max(output, 1)
            correct += (pred == y).sum().item(); total += y.size(0)
    return correct / total if total > 0 else 0


class NoisyDS(torch.utils.data.Dataset):
    def __init__(self, base, nt, nl, seed=0):
        self.base = base; self.nt = nt; self.nl = nl; self.seed = seed
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        return apply_noise(x, self.nt, self.nl, seed=self.seed + idx), y


class SpeedDS(torch.utils.data.Dataset):
    def __init__(self, base, sf): self.base = base; self.sf = sf
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]; return apply_speed(x, self.sf), y


if __name__ == '__main__':
    main()
