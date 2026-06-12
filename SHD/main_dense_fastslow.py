#!/usr/bin/env python3
"""
SHD DH-SFNN with fast-slow weights — formal experiment training script.
"""

import os, sys, csv, argparse, random, json, time, hashlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_SCRIPT_DIR, '..', 'multitimescale_xor'))
from SNN_layers.spike_dense import readout_integrator_test
from spike_dense_fastslow_shd import spike_dense_fastslow_shd


# ====================================================================
#  Dataset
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

    def forward(self, x):
        B, T, D = x.shape
        self.dense_1.set_neuron_state(B); self.dense_2.set_neuron_state(B)
        output = torch.zeros(B, 20, device=x.device)
        for t in range(T):
            _, spike = self.dense_1.forward(x[:, t, :])
            mem = self.dense_2.forward(spike)
            if t > 10: output = output + F.softmax(mem, dim=1)
        return output


# ====================================================================
#  Evaluation
# ====================================================================
def evaluate(model, loader, device):
    model.eval(); correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=False), y.to(device, non_blocking=False)
            model.dense_1.apply_mask(); pred = model(x)
            _, predicted = torch.max(pred, 1)
            correct += (predicted == y).sum().item(); total += y.size(0)
    return correct / total if total > 0 else 0


# ====================================================================
#  Argparse
# ====================================================================
def parse_args():
    p = argparse.ArgumentParser(description='SHD DH-SFNN Fast-Slow Formal Experiment')
    # Training
    p.add_argument('--epochs', type=int, default=20); p.add_argument('--lr', type=float, default=1e-2)
    p.add_argument('--batch_size', type=int, default=32); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--branch', type=int, default=4)
    # Device
    p.add_argument('--device', type=str, default='auto', choices=['auto','cuda','cpu'])
    p.add_argument('--gpu_id', type=int, default=0); p.add_argument('--cpu_only', type=int, default=0)
    p.add_argument('--amp', type=int, default=0); p.add_argument('--deterministic', type=int, default=1)
    # Data
    p.add_argument('--train_dir', type=str, default='~/zhaoyue/DH-SNN-main/data/SHD/train_1ms')
    p.add_argument('--test_dir', type=str, default='~/zhaoyue/DH-SNN-main/data/SHD/test_1ms')
    p.add_argument('--eval_subset', type=int, default=0,
                   help='use only N test samples for evaluation (0=all, saves time)')
    # Fast-slow
    p.add_argument('--use_fast_weights', type=int, default=1)
    p.add_argument('--gamma_fw', type=float, default=0.1); p.add_argument('--eta_fw', type=float, default=0.001)
    p.add_argument('--lambda_fw', type=float, default=0.95)
    p.add_argument('--rho_pre', type=float, default=0.9); p.add_argument('--rho_post', type=float, default=0.9)
    p.add_argument('--fast_clip', type=float, default=1.0)
    p.add_argument('--disable_fast_update', type=int, default=0)
    # Mask
    p.add_argument('--mask_type', type=str, default='random', choices=['random','block'])
    # Logging
    p.add_argument('--save_dir', type=str, default='results_shd/tmp')
    p.add_argument('--log_fast_diag', type=int, default=1)
    p.add_argument('--log_gpu_memory', type=int, default=1)
    p.add_argument('--diag_interval', type=int, default=5)
    p.add_argument('--overwrite', type=int, default=0)
    p.add_argument('--run_robustness_eval', type=int, default=0)
    p.add_argument('--eval_save_root', type=str, default='')
    return p.parse_args()


# ====================================================================
#  Training
# ====================================================================
def eval_acc(model, loader, device):
    """Evaluate accuracy on a data loader (in-process, no checkpoint)."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            model.dense_1.apply_mask()
            B, T = x.shape[0], x.shape[1]
            model.dense_1.set_neuron_state(B)
            model.dense_2.set_neuron_state(B)
            output = torch.zeros(B, 20, device=device)
            for t in range(T):
                _, spike = model.dense_1.forward(x[:, t, :])
                mem = model.dense_2.forward(spike)
                if t > 10:
                    output = output + F.softmax(mem, dim=1)
            _, pred = torch.max(output, 1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total if total > 0 else 0


class NoisyDS(torch.utils.data.Dataset):
    def __init__(self, base, nt, nl, seed=0):
        self.base = base; self.nt = nt; self.nl = nl; self.seed = seed
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        from evaluate_shd_robustness import apply_noise
        return apply_noise(x, self.nt, self.nl, seed=self.seed + idx), y


class SpeedDS(torch.utils.data.Dataset):
    def __init__(self, base, sf): self.base = base; self.sf = sf
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        from evaluate_shd_robustness import apply_speed
        return apply_speed(x, self.sf), y


def train(args):
    # Device
    if args.cpu_only:
        device = torch.device('cpu')
    elif args.device == 'cpu':
        device = torch.device('cpu')
    elif args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested with --device cuda, but torch.cuda.is_available() is False')
        device = torch.device(f'cuda:{args.gpu_id}')
        torch.cuda.set_device(device)
    elif args.device == 'auto' and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu_id}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')
    print(f'Device: {device}, Seed: {args.seed}')

    # Determinism
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        if args.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if device.type == 'cuda': torch.cuda.empty_cache()

    # Data
    train_dir = os.path.expanduser(args.train_dir); test_dir = os.path.expanduser(args.test_dir)
    train_ds = SHDDataset(train_dir); test_ds = SHDDataset(test_dir)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_variable_length)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=True,
                             collate_fn=collate_variable_length)
    print(f'Train: {len(train_ds)}, Test: {len(test_ds)}')

    # Fast eval subset
    eval_loader = test_loader
    if args.eval_subset > 0 and args.eval_subset < len(test_ds):
        eval_subset = torch.utils.data.Subset(test_ds, list(range(args.eval_subset)))
        eval_loader = DataLoader(eval_subset, batch_size=args.batch_size, shuffle=False,
                                 collate_fn=collate_variable_length)
        print(f'Eval subset: {args.eval_subset} samples')

    # Model
    model = SHDModel(
        input_dim=700, hidden_dim=64, num_classes=20, branch=args.branch, device=device,
        mask_type=args.mask_type,
        use_fast_weights=bool(args.use_fast_weights), gamma_fw=args.gamma_fw,
        eta_fw=args.eta_fw, lambda_fw=args.lambda_fw,
        rho_pre=args.rho_pre, rho_post=args.rho_post, fast_clip=args.fast_clip,
        disable_fast_update=bool(args.disable_fast_update))
    model.to(device)

    # Config & Mask info
    save_dir = args.save_dir; os.makedirs(save_dir, exist_ok=True)
    config = {k: str(v) if isinstance(v, (torch.device, type)) else v
              for k, v in vars(args).items()}
    mask_md5 = hashlib.md5(model.dense_1.mask.cpu().numpy().tobytes()).hexdigest()
    config.update({'torch_version': torch.__version__,
                   'cuda_version': torch.version.cuda if torch.cuda.is_available() else 'N/A',
                   'cudnn_version': torch.backends.cudnn.version() if torch.cuda.is_available() else 'N/A',
                   'hidden_dim': 64, 'input_dim': 700, 'num_classes': 20, 'save_dir': save_dir,
                   'mask_md5': mask_md5, 'mask_shape': list(model.dense_1.mask.shape),
                   'mask_sum': model.dense_1.mask.sum().item()})
    with open(os.path.join(save_dir, 'config.json'), 'w') as f: json.dump(config, f, indent=2)
    with open(os.path.join(save_dir, 'mask_info.json'), 'w') as f:
        json.dump(model.dense_1.get_mask_info(), f, indent=2)

    # Optimizer
    base_params = [model.dense_2.dense.weight, model.dense_2.dense.bias,
                   model.dense_1.dense.weight, model.dense_1.dense.bias]
    optimizer = torch.optim.Adam([
        {'params': base_params, 'lr': args.lr},
        {'params': model.dense_2.tau_m, 'lr': args.lr * 2},
        {'params': model.dense_1.tau_m, 'lr': args.lr * 2},
        {'params': model.dense_1.tau_n, 'lr': args.lr * 2}], lr=args.lr)
    scheduler = StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == 'cuda' else None

    # CSV loggers
    log_csv = os.path.join(save_dir, 'log.csv')
    log_fields = ['epoch', 'train_loss', 'train_acc', 'test_acc', 'lr', 'best_test_acc',
                  'gpu_mem_alloc_mb', 'gpu_mem_reserved_mb',
                  'use_fast_weights', 'gamma_fw', 'eta_fw', 'mask_type']
    with open(log_csv, 'w', newline='') as f: csv.DictWriter(f, fieldnames=log_fields).writeheader()

    gpu_csv = os.path.join(save_dir, 'gpu_memory.csv') if args.log_gpu_memory else None
    if gpu_csv:
        with open(gpu_csv, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=['epoch','allocated_mb','reserved_mb','max_allocated_mb']).writeheader()

    # Diag
    diag_csv = None
    if args.log_fast_diag and args.use_fast_weights:
        model.dense_1.log_diag = True
        diag_csv = os.path.join(save_dir, 'fast_diag.csv')
        diag_fields = ['epoch', 'timestep', 'W_fast_norm', 'fast_current_norm',
                       'slow_current_norm', 'fast_current_ratio', 'spike_rate',
                       'clip_saturation',
                       'branch_0_fast_ratio', 'branch_1_fast_ratio',
                       'branch_2_fast_ratio', 'branch_3_fast_ratio',
                       'branch_imbalance_ratio', 'branch_cv']
        with open(diag_csv, 'w', newline='') as f: csv.DictWriter(f, fieldnames=diag_fields).writeheader()

    best_test_acc = 0; test_acc = 0.0; best_epoch = -1

    for epoch in range(args.epochs):
        if device.type == 'cuda': torch.cuda.empty_cache()
        model.train(); model.dense_1.apply_mask()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=False), y.to(device, non_blocking=False)
            model.dense_1.apply_mask(); optimizer.zero_grad(set_to_none=True)

            if scaler:
                with torch.cuda.amp.autocast():
                    pred = model(x); loss = criterion(pred, y)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            else:
                pred = model(x); loss = criterion(pred, y)
                loss.backward(); optimizer.step()

            train_loss_sum += loss.item()
            _, predicted = torch.max(pred, 1)
            train_correct += (predicted == y).sum().item(); train_total += y.size(0)

        scheduler.step()
        train_acc = train_correct / train_total if train_total > 0 else 0
        # Evaluate every 2 epochs + first + last
        if epoch % 2 == 0 or epoch == 0 or epoch == args.epochs - 1:
            try:
                test_acc = evaluate(model, eval_loader, device)
            except RuntimeError as e:
                if 'CUDA' in str(e) or 'CUDAGuard' in str(e):
                    print(f'  [WARN] CUDA eval error, retrying after cache clear...')
                    torch.cuda.empty_cache(); time.sleep(2)
                    try: test_acc = evaluate(model, eval_loader, device)
                    except: pass
        if test_acc > best_test_acc:
            best_test_acc = test_acc; best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(save_dir, 'model_best.pth'))

        avg_loss = train_loss_sum / len(train_loader)
        lr = optimizer.param_groups[0]['lr']

        # GPU memory
        gpu_alloc = gpu_reserved = gpu_max = 0
        if device.type == 'cuda':
            gpu_alloc = torch.cuda.memory_allocated() / 1e6
            gpu_reserved = torch.cuda.memory_reserved() / 1e6
            gpu_max = torch.cuda.max_memory_allocated() / 1e6
            if args.log_gpu_memory and gpu_csv:
                with open(gpu_csv, 'a', newline='') as f:
                    csv.DictWriter(f, fieldnames=['epoch','allocated_mb','reserved_mb','max_allocated_mb']).writerow(
                        {'epoch': epoch, 'allocated_mb': f'{gpu_alloc:.1f}',
                         'reserved_mb': f'{gpu_reserved:.1f}', 'max_allocated_mb': f'{gpu_max:.1f}'})

        fw_str = 'ON' if args.use_fast_weights else 'OFF'
        print(f'Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Train: {train_acc:.4f} | '
              f'Test: {test_acc:.4f} | Best: {best_test_acc:.4f} | LR: {lr:.5f} | FW: {fw_str}', flush=True)

        with open(log_csv, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow({
                'epoch': epoch, 'train_loss': f'{avg_loss:.4f}', 'train_acc': f'{train_acc:.4f}',
                'test_acc': f'{test_acc:.4f}', 'lr': f'{lr:.5e}', 'best_test_acc': f'{best_test_acc:.4f}',
                'gpu_mem_alloc_mb': f'{gpu_alloc:.1f}', 'gpu_mem_reserved_mb': f'{gpu_reserved:.1f}',
                'use_fast_weights': int(args.use_fast_weights), 'gamma_fw': args.gamma_fw,
                'eta_fw': args.eta_fw, 'mask_type': args.mask_type})

        # Diag (sample every diag_interval epochs)
        if diag_csv and epoch % args.diag_interval == 0:
            diag = model.dense_1.get_diag()
            if diag and len(diag.get('t', [])) > 0:
                with open(diag_csv, 'a', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=diag_fields)
                    step = max(1, len(diag['t']) // 20)  # sample ~20 points
                    for idx in range(0, len(diag['t']), step):
                        row = {'epoch': epoch, 'timestep': diag['t'][idx]}
                        for k in diag_fields:
                            if k in ('epoch', 'timestep'): continue
                            row[k] = f'{diag[k][idx]:.6e}' if idx < len(diag.get(k, [])) else ''
                        w.writerow(row)

    # Always save final checkpoint
    torch.save(model.state_dict(), os.path.join(save_dir, 'model_final.pth'))
    # Save checkpoint info
    mask_bytes = model.dense_1.mask.cpu().numpy().tobytes()
    ckpt_info = {'best_test_acc': best_test_acc, 'best_epoch': best_epoch,
                 'final_test_acc': test_acc, 'mask_md5': hashlib.md5(mask_bytes).hexdigest(),
                 'mask_shape': list(model.dense_1.mask.shape),
                 'mask_sum': model.dense_1.mask.sum().item()}
    with open(os.path.join(save_dir, 'checkpoint_info.json'), 'w') as f:
        json.dump(ckpt_info, f, indent=2)
    print(f'Best: epoch={best_epoch} acc={best_test_acc:.4f} | Final acc={test_acc:.4f}')

    # ---- In-process robustness eval (no checkpoint reload) ----
    if args.run_robustness_eval:
        eval_root = args.eval_save_root or save_dir
        test_dir = os.path.expanduser(args.test_dir)
        test_ds = SHDDataset(test_dir)
        model.eval()

        # Clean eval
        clean_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                  collate_fn=collate_variable_length)
        clean_acc = eval_acc(model, clean_loader, device)
        print(f'[ROBUST] Clean: {clean_acc:.4f}')

        # Noise eval
        for nt, nl in [('drop', 0.10), ('insert', 0.002), ('jitter', 2),
                       ('channel_dropout', 0.10)]:
            nds = NoisyDS(test_ds, nt, nl, args.seed)
            nloader = DataLoader(nds, batch_size=args.batch_size, shuffle=False,
                                 collate_fn=collate_variable_length)
            nacc = eval_acc(model, nloader, device)
            sd = f'{eval_root}/noise/{args.mask_type}_{"fw" if args.use_fast_weights else "base"}/seed{args.seed}'
            os.makedirs(sd, exist_ok=True)
            with open(f'{sd}/{nt}_{nl}.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['noise_type','noise_level','test_acc','clean_acc','acc_drop'])
                w.writeheader(); w.writerow({'noise_type':nt,'noise_level':nl,'test_acc':nacc,
                                             'clean_acc':clean_acc,'acc_drop':clean_acc-nacc})
            print(f'  noise {nt} {nl}: {nacc:.4f} (drop {clean_acc-nacc:.4f})')

        # Speed eval
        for sf in [0.85, 1.00, 1.15]:
            sds = SpeedDS(test_ds, sf)
            sloader = DataLoader(sds, batch_size=args.batch_size, shuffle=False,
                                 collate_fn=collate_variable_length)
            sacc = eval_acc(model, sloader, device)
            sd = f'{eval_root}/speed/{args.mask_type}_{"fw" if args.use_fast_weights else "base"}/seed{args.seed}'
            os.makedirs(sd, exist_ok=True)
            with open(f'{sd}/speed_{sf}.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['speed_factor','test_acc','clean_acc','acc_drop'])
                w.writeheader(); w.writerow({'speed_factor':sf,'test_acc':sacc,
                                             'clean_acc':clean_acc,'acc_drop':clean_acc-sacc})
            print(f'  speed {sf}: {sacc:.4f} (drop {clean_acc-sacc:.4f})')

        print(f'[ROBUST] DONE')

    return model


if __name__ == '__main__':
    args = parse_args()
    train(args)  # returns model (used in-process, no need to save)
