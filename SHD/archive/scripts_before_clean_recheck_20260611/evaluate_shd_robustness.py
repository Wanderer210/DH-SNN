#!/usr/bin/env python3
"""
SHD Robustness Evaluation: noise, speed, speaker adaptation.
Trains model fresh (or loads checkpoint), then evaluates under perturbations.
"""

import os, sys, csv, json, argparse, random, time, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from collections import defaultdict

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, '..', 'multitimescale_xor'))
from SNN_layers.spike_dense import readout_integrator_test
from spike_dense_fastslow_shd import spike_dense_fastslow_shd


# ====================================================================
#  Dataset with speaker info
# ====================================================================
class SHDDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir):
        self.files = sorted([os.path.join(data_dir, f) for f in os.listdir(data_dir)
                             if f.endswith('.npy')])
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        x = torch.from_numpy(np.load(self.files[idx])).float()
        y = int(self.files[idx].split('_')[-1].split('.')[0])
        return x, y


def collate_variable_length(batch):
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)
    padded = torch.zeros(len(xs), max_len, xs[0].size(1))
    for i, x in enumerate(xs): padded[i, :x.size(0), :] = x
    return padded, torch.tensor(ys)


# ====================================================================
#  Speaker mapping
# ====================================================================
def load_speaker_map(h5_path, npy_dir):
    """Map each .npy file to its speaker ID from HDF5 metadata."""
    import tables
    f = tables.open_file(h5_path, mode='r')
    speakers = f.root.extra.speaker[:]
    f.close()
    # speaker[i] corresponds to sample i
    files = sorted([f for f in os.listdir(npy_dir) if f.endswith('.npy')])
    # Map filename -> speaker
    spk_map = {}
    for i, fname in enumerate(files):
        if i < len(speakers):
            spk_map[os.path.join(npy_dir, fname)] = int(speakers[i])
    return spk_map


# ====================================================================
#  Noise perturbations on spike tensors
# ====================================================================
def apply_noise(x, noise_type, noise_level, seed=None):
    """Apply spike-level noise to a single sample x (T, C). Returns perturbed x."""
    if seed is not None:
        torch.manual_seed(seed)
    T, C = x.shape
    x_out = x.clone()

    if noise_type == 'drop':
        # Delete existing spikes with probability noise_level
        spike_mask = x_out > 0
        drop_mask = torch.rand(T, C) < noise_level
        x_out[spike_mask & drop_mask] = 0

    elif noise_type == 'insert':
        # Insert spikes at silent bins with probability noise_level
        silent = x_out == 0
        insert_mask = torch.rand(T, C) < noise_level
        x_out[silent & insert_mask] = 1.0

    elif noise_type == 'jitter':
        # Jitter spike times by random offset within [-noise_level, +noise_level]
        spike_t, spike_c = torch.where(x_out > 0)
        if len(spike_t) > 0:
            jitter = torch.randint(-int(noise_level), int(noise_level) + 1, (len(spike_t),))
            new_t = (spike_t + jitter).clamp(0, T - 1)
            x_out[:] = 0  # clear all
            x_out[new_t, spike_c] = 1.0

    elif noise_type == 'channel_dropout':
        # Zero out random channels
        n_drop = int(C * noise_level)
        drop_ch = torch.randperm(C)[:n_drop]
        x_out[:, drop_ch] = 0

    elif noise_type == 'mixed':
        # drop + jitter + insert
        # drop 10%
        spike_mask = x_out > 0
        x_out[spike_mask & (torch.rand(T, C) < 0.10)] = 0
        # jitter 2 bins
        spike_t, spike_c = torch.where(x_out > 0)
        if len(spike_t) > 0:
            jitter = torch.randint(-2, 3, (len(spike_t),))
            new_t = (spike_t + jitter).clamp(0, T - 1)
            x_out[:] = 0
            x_out[new_t, spike_c] = 1.0
        # insert 0.2%
        silent = x_out == 0
        x_out[silent & (torch.rand(T, C) < 0.002)] = 1.0

    return x_out


# ====================================================================
#  Speed perturbation
# ====================================================================
def apply_speed(x, speed_factor):
    """Rescale time axis. x: (T, C). Returns perturbed x and new T."""
    T, C = x.shape
    new_T = max(1, int(round(T * speed_factor)))
    new_x = torch.zeros(new_T, C)
    for t in range(T):
        if x[t].sum() > 0:
            new_t = min(int(round(t * speed_factor)), new_T - 1)
            new_x[new_t] = (new_x[new_t].bool() | x[t].bool()).float()  # OR for collisions
    return new_x


# ====================================================================
#  Model
# ====================================================================
class SHDModel(nn.Module):
    def __init__(self, input_dim=700, hidden_dim=64, num_classes=20, branch=4,
                 device='cpu', mask_type='random', use_fast_weights=True,
                 gamma_fw=0.1, eta_fw=0.001, lambda_fw=0.95,
                 rho_pre=0.9, rho_post=0.9, fast_clip=1.0, disable_fast_update=False):
        super().__init__()
        self.dense_1 = spike_dense_fastslow_shd(
            input_dim, hidden_dim, tau_ninitializer='uniform', low_n=2, high_n=6,
            vth=1, dt=1, branch=branch, device=device, bias=True, test_sparsity=False,
            mask_type=mask_type,
            use_fast_weights=use_fast_weights, gamma_fw=gamma_fw, eta_fw=eta_fw,
            lambda_fw=lambda_fw, rho_pre=rho_pre, rho_post=rho_post,
            fast_clip=fast_clip, disable_fast_update=disable_fast_update)
        self.dense_2 = readout_integrator_test(hidden_dim, num_classes, dt=1, device=device)
        nn.init.xavier_normal_(self.dense_2.dense.weight)
        nn.init.constant_(self.dense_2.dense.bias, 0)

    def forward(self, x, reset_state=True):
        B, T, D = x.shape
        if reset_state:
            self.dense_1.set_neuron_state(B); self.dense_2.set_neuron_state(B)
        output = torch.zeros(B, 20, device=x.device)
        for t in range(T):
            _, spike = self.dense_1.forward(x[:, t, :])
            mem = self.dense_2.forward(spike)
            if t > 10: output = output + F.softmax(mem, dim=1)
        return output

    def forward_no_reset(self, x):
        """Forward without resetting state (for speaker adaptation carry mode)."""
        return self.forward(x, reset_state=False)


# ====================================================================
#  Training
# ====================================================================
def train_model(args, device):
    """Train a model from scratch. Returns trained model."""
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.empty_cache()

    train_dir = os.path.expanduser(args.train_dir)
    train_ds = SHDDataset(train_dir)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_variable_length)

    model = SHDModel(
        input_dim=700, hidden_dim=64, num_classes=20, branch=args.branch, device=device,
        mask_type=args.mask_type,
        use_fast_weights=bool(args.use_fast_weights), gamma_fw=args.gamma_fw,
        eta_fw=args.eta_fw, lambda_fw=args.lambda_fw,
        rho_pre=args.rho_pre, rho_post=args.rho_post, fast_clip=args.fast_clip,
        disable_fast_update=bool(args.disable_fast_update))
    model.to(device)

    base_params = [model.dense_2.dense.weight, model.dense_2.dense.bias,
                   model.dense_1.dense.weight, model.dense_1.dense.bias]
    optimizer = torch.optim.Adam([
        {'params': base_params, 'lr': args.lr},
        {'params': model.dense_2.tau_m, 'lr': args.lr * 2},
        {'params': model.dense_1.tau_m, 'lr': args.lr * 2},
        {'params': model.dense_1.tau_n, 'lr': args.lr * 2}], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        if device.type == 'cuda': torch.cuda.empty_cache()
        model.train(); model.dense_1.apply_mask()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            model.dense_1.apply_mask(); optimizer.zero_grad(set_to_none=True)
            pred = model(x); loss = criterion(pred, y)
            loss.backward(); optimizer.step()
        scheduler.step()

    # Save checkpoint
    ckpt_dir = os.path.join(args.save_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, 'model.pth'))
    return model


# ====================================================================
#  Evaluation with diag
# ====================================================================
def evaluate_with_diag(model, loader, device, collect_diag=False):
    """Evaluate and optionally collect per-sample diag."""
    model.eval()
    correct, total = 0, 0
    diag_list = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            model.dense_1.apply_mask()
            pred = model(x)
            _, predicted = torch.max(pred, 1)
            correct += (predicted == y).sum().item(); total += y.size(0)
            if collect_diag and hasattr(model.dense_1, 'get_diag'):
                d = model.dense_1.get_diag()
                if d: diag_list.append(d)
    acc = correct / total if total > 0 else 0

    if diag_list:
        agg = {}
        keys = diag_list[0].keys()
        for k in keys:
            vals = []
            for d in diag_list:
                if k in d and len(d[k]) > 0:
                    try: vals.append(np.mean([float(v) for v in d[k][-5:]]))  # last 5 timesteps
                    except: pass
            agg[k] = np.mean(vals) if vals else 0.0
        return acc, agg
    return acc, {}


# ====================================================================
#  Main evaluation
# ====================================================================
def run_eval(args):
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    if device.type == 'cuda': torch.cuda.set_device(device)
    print(f'Device: {device}, Seed: {args.seed}, Mode: {args.mode}')

    save_dir = args.save_dir; os.makedirs(save_dir, exist_ok=True)
    test_dir = os.path.expanduser(args.test_dir)

    # ---- Train model ----
    print('Training model...')
    model = train_model(args, device)

    # ---- Prepare test data with perturbation ----
    test_ds = SHDDataset(test_dir)
    results = []

    if args.perturbation == 'none':
        # Clean evaluation
        loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_variable_length)
        acc, diag = evaluate_with_diag(model, loader, device, collect_diag=args.log_fast_diag)
        results.append({'perturbation': 'clean', 'test_acc': acc, **diag})

    elif args.perturbation == 'noise':
        for level in args.noise_levels:
            print(f'  Noise: {args.noise_type} level={level}')
            noisy_ds = NoisyDataset(test_ds, args.noise_type, level, seed=args.seed)
            loader = DataLoader(noisy_ds, batch_size=args.batch_size, shuffle=False,
                                collate_fn=collate_variable_length)
            acc, diag = evaluate_with_diag(model, loader, device, collect_diag=args.log_fast_diag)
            clean_acc, _ = evaluate_with_diag(model,
                DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length),
                device, collect_diag=False)
            results.append({
                'perturbation': 'noise', 'noise_type': args.noise_type, 'noise_level': level,
                'test_acc': acc, 'clean_acc': clean_acc, 'acc_drop': clean_acc - acc, **diag})

    elif args.perturbation == 'speed':
        for sf in args.speed_factors:
            print(f'  Speed: {sf}')
            speed_ds = SpeedDataset(test_ds, sf)
            loader = DataLoader(speed_ds, batch_size=args.batch_size, shuffle=False,
                                collate_fn=collate_variable_length)
            acc, diag = evaluate_with_diag(model, loader, device, collect_diag=args.log_fast_diag)
            clean_acc, _ = evaluate_with_diag(model,
                DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length),
                device, collect_diag=False)
            # Mean new sequence length
            lengths = [len(speed_ds[i][0]) for i in range(min(100, len(speed_ds)))]
            results.append({
                'perturbation': 'speed', 'speed_factor': sf,
                'test_acc': acc, 'clean_acc': clean_acc, 'acc_drop': clean_acc - acc,
                'mean_T': np.mean(lengths), **diag})

    elif args.perturbation == 'speaker_adapt':
        spk_map = load_speaker_map(
            os.path.join(os.path.dirname(test_dir), 'shd_test.h5'), test_dir)
        # Group samples by speaker
        spk_samples = defaultdict(list)
        for fname in sorted(test_ds.files):
            spk = spk_map.get(fname, -1)
            if spk >= 0: spk_samples[spk].append(fname)

        for support_size in args.support_sizes:
            for adapt_mode in args.speaker_adapt_modes:
                print(f'  Speaker adapt: support={support_size}, mode={adapt_mode}')
                query_accs = []
                for spk_id, files in spk_samples.items():
                    if len(files) < support_size + 1: continue
                    support_files = files[:support_size]
                    query_files = files[support_size:]
                    # Load with batch_size=1 for state consistency
                    if adapt_mode == 'reset_per_utterance':
                        # Each query resets state
                        q_acc = _eval_files(model, query_files, device, reset_each=True)
                    else:  # carry_within_speaker
                        # Warm up on support
                        _eval_files(model, support_files, device, reset_each=False, start_reset=True)
                        # Evaluate query without reset between
                        q_acc = _eval_files(model, query_files, device, reset_each=False, start_reset=False)
                    query_accs.append(q_acc)
                results.append({
                    'perturbation': 'speaker_adapt', 'support_size': support_size,
                    'speaker_adapt_mode': adapt_mode,
                    'query_acc': np.mean(query_accs) if query_accs else 0,
                    'n_speakers': len(query_accs)})

    # ---- Save results ----
    csv_path = os.path.join(save_dir, 'robustness_result.csv')
    if results:
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=results[0].keys())
            w.writeheader(); w.writerows(results)
        print(f'Saved: {csv_path}')

    # Config
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    return results


# ====================================================================
#  Helper datasets
# ====================================================================
class NoisyDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds, noise_type, noise_level, seed=0):
        self.base = base_ds; self.noise_type = noise_type
        self.noise_level = noise_level; self.seed = seed
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        return apply_noise(x, self.noise_type, self.noise_level, seed=self.seed + idx), y


class SpeedDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds, speed_factor):
        self.base = base_ds; self.sf = speed_factor
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        return apply_speed(x, self.sf), y


def _eval_files(model, files, device, reset_each=True, start_reset=True):
    """Evaluate model on a list of .npy files, with state control."""
    correct, total = 0, 0
    if start_reset:
        model.dense_1.set_neuron_state(1); model.dense_2.set_neuron_state(1)
    for fname in files:
        if reset_each:
            model.dense_1.set_neuron_state(1); model.dense_2.set_neuron_state(1)
        x = torch.from_numpy(np.load(fname)).float().unsqueeze(0).to(device)
        model.dense_1.apply_mask()
        T = x.size(1); output = torch.zeros(1, 20, device=device)
        for t in range(T):
            _, spike = model.dense_1.forward(x[:, t, :])
            mem = model.dense_2.forward(spike)
            if t > 10: output = output + F.softmax(mem, dim=1)
        y_str = fname.split('_')[-1]; y = int(y_str.split('.')[0])
        _, predicted = torch.max(output, 1)
        correct += (predicted.item() == y); total += 1
    return correct / total if total > 0 else 0


# ====================================================================
#  CLI
# ====================================================================
def parse_args():
    p = argparse.ArgumentParser(description='SHD Robustness Evaluation')
    # Model/training
    p.add_argument('--epochs', type=int, default=20); p.add_argument('--lr', type=float, default=1e-2)
    p.add_argument('--batch_size', type=int, default=32); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--branch', type=int, default=4)
    p.add_argument('--mode', type=str, default='fastslow_default')
    # Fast-slow
    p.add_argument('--use_fast_weights', type=int, default=1)
    p.add_argument('--gamma_fw', type=float, default=0.1); p.add_argument('--eta_fw', type=float, default=0.001)
    p.add_argument('--lambda_fw', type=float, default=0.95)
    p.add_argument('--rho_pre', type=float, default=0.9); p.add_argument('--rho_post', type=float, default=0.9)
    p.add_argument('--fast_clip', type=float, default=1.0)
    p.add_argument('--disable_fast_update', type=int, default=0)
    p.add_argument('--mask_type', type=str, default='random')
    # Device/data
    p.add_argument('--device', type=str, default='cuda'); p.add_argument('--gpu_id', type=int, default=0)
    p.add_argument('--train_dir', type=str, default='~/zhaoyue/DH-SNN-main/data/SHD/train_1ms')
    p.add_argument('--test_dir', type=str, default='~/zhaoyue/DH-SNN-main/data/SHD/test_1ms')
    p.add_argument('--save_dir', type=str, default='results_shd/robustness/tmp')
    # Perturbation
    p.add_argument('--perturbation', type=str, default='none',
                   choices=['none','noise','speed','speaker_adapt'])
    p.add_argument('--noise_type', type=str, default='drop')
    p.add_argument('--noise_levels', type=float, nargs='+', default=[0.1])
    p.add_argument('--speed_factors', type=float, nargs='+', default=[0.85,1.0,1.15])
    p.add_argument('--support_sizes', type=int, nargs='+', default=[0,3])
    p.add_argument('--speaker_adapt_modes', type=str, nargs='+',
                   default=['reset_per_utterance','carry_within_speaker'])
    # Logging
    p.add_argument('--log_fast_diag', type=int, default=1)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu_id))
    run_eval(args)
