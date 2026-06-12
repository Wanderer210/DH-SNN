#!/usr/bin/env python3
"""
Unified SHD Robustness Evaluation. Uses checkpoint with mask buffer, fixed subset,
and controlled eval protocol. Implements spike-level noise and speed perturbations.
"""
import os, sys, csv, json, argparse, random, hashlib
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader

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


class FixedSubsetDS(torch.utils.data.Dataset):
    def __init__(self, base_ds, indices):
        self.base = base_ds; self.indices = indices
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        return self.base[self.indices[idx]]


# ====================================================================
#  Model (same as evaluate_clean_consistent.py)
# ====================================================================
class SHDModel(torch.nn.Module):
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
        torch.nn.init.xavier_normal_(self.dense_2.dense.weight)
        torch.nn.init.constant_(self.dense_2.dense.bias, 0)


# ====================================================================
#  Spike-level noise perturbations
# ====================================================================
def apply_drop_noise(x, p, seed):
    """Delete each existing spike with probability p. x: [T, C] float tensor."""
    rng = random.Random(seed)
    T, C = x.shape
    result = x.clone()
    spike_mask = x > 0
    spike_indices = torch.where(spike_mask)
    for ti, ci in zip(spike_indices[0].tolist(), spike_indices[1].tolist()):
        if rng.random() < p:
            result[ti, ci] = 0.0
    return result


def apply_jitter_noise(x, k, seed):
    """Shift each spike time by random offset in [-k, +k] bins. x: [T, C]."""
    rng = random.Random(seed)
    T, C = x.shape
    result = torch.zeros(T, C)
    spike_mask = x > 0
    spike_indices = torch.where(spike_mask)
    for ti, ci in zip(spike_indices[0].tolist(), spike_indices[1].tolist()):
        new_t = ti + rng.randint(-k, k)
        new_t = max(0, min(T - 1, new_t))
        result[new_t, ci] = 1.0  # binary OR
    return result


def apply_channel_dropout_noise(x, p, seed):
    """Zero out each channel with probability p. x: [T, C]."""
    rng = random.Random(seed)
    T, C = x.shape
    result = x.clone()
    n_dropped = 0
    for c in range(C):
        if rng.random() < p:
            result[:, c] = 0.0
            n_dropped += 1
    return result


def apply_insert_by_count_noise(x, r, seed):
    """Insert round(N_spikes * r) random spikes. x: [T, C]."""
    rng = random.Random(seed)
    T, C = x.shape
    result = x.clone()
    n_spikes = int((x > 0).sum().item())
    n_insert = max(0, int(round(n_spikes * r)))
    # Generate random positions
    for _ in range(n_insert):
        t = rng.randint(0, T - 1)
        c = rng.randint(0, C - 1)
        result[t, c] = 1.0  # binary, no double-count
    return result


def apply_mixed_noise(x, drop_prob, jitter_bins, insert_ratio, seed):
    """Apply drop + jitter + insert_by_count sequentially, each with own sub-seed."""
    x1 = apply_drop_noise(x, drop_prob, seed)
    x2 = apply_jitter_noise(x1, jitter_bins, seed + 100000)
    x3 = apply_insert_by_count_noise(x2, insert_ratio, seed + 200000)
    return x3


# ====================================================================
#  Speed perturbation
# ====================================================================
def apply_speed(x, speed_factor):
    """Rescale time axis. x: [T, C]. Returns [new_T, C]."""
    T, C = x.shape
    new_T = max(1, int(round(T * speed_factor)))
    result = torch.zeros(new_T, C)
    spike_mask = x > 0
    spike_indices = torch.where(spike_mask)
    for ti, ci in zip(spike_indices[0].tolist(), spike_indices[1].tolist()):
        new_t = min(int(round(ti * speed_factor)), new_T - 1)
        result[new_t, ci] = 1.0  # binary OR
    return result


# ====================================================================
#  Evaluation core
# ====================================================================
def eval_one_condition(model, loader, device, use_fast_weights, reset_fast_state,
                       log_fast_diag=False, record_per_sample=False):
    """Evaluate model on a data loader. Returns metrics dict."""
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    correct, total = 0, 0
    total_loss = 0.0
    per_sample = []
    all_fast_diag = []
    W_fast_norms = []
    fast_ratios = []
    branch_imb = []
    spike_rates = []

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            B, T = x.shape[0], x.shape[1]

            # Reset fast state per utterance (canonical protocol)
            if reset_fast_state == 'per_utterance' or batch_idx == 0:
                model.dense_1.apply_mask()
                model.dense_1.set_neuron_state(B)
                model.dense_2.set_neuron_state(B)
                output = torch.zeros(B, 20, device=device)
                for t in range(T):
                    _, spike = model.dense_1.forward(x[:, t, :])
                    mem = model.dense_2.forward(spike)
                    if t > 10: output = output + F.softmax(mem, dim=1)

            loss = criterion(output, y)
            total_loss += loss.item() * B
            _, pred = torch.max(output, 1)
            correct += (pred == y).sum().item()
            total += B

            if record_per_sample:
                for i in range(B):
                    per_sample.append({
                        'batch_idx': batch_idx, 'sample_i': i,
                        'true_label': int(y[i].item()),
                        'pred_label': int(pred[i].item()),
                        'correct': int(pred[i].item() == y[i].item()),
                    })

            # Collect fast diag from last batch per utterance
            if use_fast_weights and hasattr(model.dense_1, 'W_fast'):
                diag = model.dense_1.get_diag()
                if diag and diag.get('W_fast_norm'):
                    W_fast_norms.append(float(np.mean(diag['W_fast_norm'])))
                    fast_ratios.append(float(np.mean(diag['fast_current_ratio'])))
                    branch_imb.append(float(np.mean(diag['branch_imbalance_ratio'])))
                    spike_rates.append(float(np.mean(diag['spike_rate'])))
                if log_fast_diag and diag:
                    all_fast_diag.append(diag)

    result = {
        'test_acc': correct / total if total > 0 else 0,
        'test_loss': total_loss / total if total > 0 else 0,
        'n_samples': total, 'n_correct': correct,
        'W_fast_norm_mean': float(np.mean(W_fast_norms)) if W_fast_norms else 0.0,
        'fast_current_ratio_mean': float(np.mean(fast_ratios)) if fast_ratios else 0.0,
        'branch_imbalance_ratio_mean': float(np.mean(branch_imb)) if branch_imb else 0.0,
        'spike_rate_mean': float(np.mean(spike_rates)) if spike_rates else 0.0,
        'per_sample': per_sample, 'fast_diag': all_fast_diag,
    }
    return result


# ====================================================================
#  Perturbed dataset wrapper
# ====================================================================
class PerturbedDS(torch.utils.data.Dataset):
    def __init__(self, base_ds, noise_fn, seed_offset=0):
        self.base = base_ds
        self.noise_fn = noise_fn  # callable: (x, seed) -> (perturbed_x, meta_dict)
        self.seed_offset = seed_offset

    def __len__(self): return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        px, meta = self.noise_fn(x, self.seed_offset + idx)
        # Store meta on the sample for later inspection
        return px, y, idx, meta


def collate_perturbed(batch):
    """Like collate_variable_length but also handles metadata."""
    xs, ys, idxs, metas = zip(*batch)
    max_len = max(x.size(0) for x in xs)
    padded = torch.zeros(len(xs), max_len, xs[0].size(1))
    for i, x in enumerate(xs): padded[i, :x.size(0), :] = x
    return padded, torch.tensor(ys), list(idxs), list(metas)


# ====================================================================
#  Main
# ====================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_dir', type=str, required=True)
    parser.add_argument('--mode', type=str, default='unknown')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--test_dir', type=str,
                        default=os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/test_1ms'))
    parser.add_argument('--subset_json', type=str, required=True)
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--reset_fast_state', type=str, default='per_utterance')
    parser.add_argument('--perturbation', type=str, default='clean',
                        choices=['clean', 'noise', 'speed'])
    # Noise types
    parser.add_argument('--noise_type', type=str, default='none',
                        choices=['none', 'drop', 'jitter', 'channel_dropout',
                                 'insert_by_count', 'mixed'])
    parser.add_argument('--drop_prob', type=float, default=0.1)
    parser.add_argument('--jitter_bins', type=int, default=2)
    parser.add_argument('--channel_dropout_prob', type=float, default=0.1)
    parser.add_argument('--insert_ratio', type=float, default=0.2)
    # Speed
    parser.add_argument('--speed_factor', type=float, default=1.0)
    # Diag
    parser.add_argument('--log_fast_diag', type=int, default=1)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--allow_legacy_mask', type=int, default=0)
    parser.add_argument('--clean_acc_reference_override', type=float, default=None,
                        help='Reuse a previously computed clean accuracy for noise/speed eval.')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    perturbation_seed = args.seed * 10000 + hash(args.noise_type) % 10000

    # ---- Device ----
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested with --device cuda, but torch.cuda.is_available() is False')
        device = torch.device(f'cuda:{args.gpu_id}')
        torch.cuda.set_device(device)
        if args.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    else:
        device = torch.device('cpu')

    # ---- Load subset ----
    with open(args.subset_json) as f:
        subset_info = json.load(f)
    subset_indices = subset_info['selected_indices']

    # ---- Load config ----
    config_path = os.path.join(args.checkpoint_dir, 'config.json')
    with open(config_path) as f:
        cfg = json.load(f)

    use_fast_weights = bool(cfg.get('use_fast_weights', 1))
    mask_type = cfg.get('mask_type', 'random')

    # ---- Create model ----
    torch.manual_seed(cfg.get('seed', args.seed))
    np.random.seed(cfg.get('seed', args.seed))
    random.seed(cfg.get('seed', args.seed))

    model = SHDModel(
        input_dim=700, hidden_dim=64, num_classes=20, branch=cfg.get('branch', 4),
        device=device, mask_type=mask_type, use_fast_weights=use_fast_weights,
        gamma_fw=cfg.get('gamma_fw', 0.1), eta_fw=cfg.get('eta_fw', 0.001),
        lambda_fw=cfg.get('lambda_fw', 0.95),
        rho_pre=cfg.get('rho_pre', 0.9), rho_post=cfg.get('rho_post', 0.9),
        fast_clip=cfg.get('fast_clip', 1.0),
        disable_fast_update=bool(cfg.get('disable_fast_update', 0)))

    # ---- Load checkpoint ----
    ckpt_path = None
    for candidate in ['model_best.pth', 'model_final.pth']:
        p = os.path.join(args.checkpoint_dir, candidate)
        if os.path.exists(p):
            ckpt_path = p
            break
    if ckpt_path is None:
        print(f'ERROR: No checkpoint found in {args.checkpoint_dir}')
        sys.exit(1)
    print(f'Checkpoint: {ckpt_path}')

    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)

    # Mask gate
    mask_in_ckpt = 'dense_1.mask' in state
    mask_source = ''
    mask_md5 = ''
    if mask_in_ckpt:
        mask_source = 'checkpoint_buffer'
        ckpt_mask = state['dense_1.mask']
        mask_md5 = hashlib.md5(ckpt_mask.cpu().numpy().tobytes()).hexdigest()
    else:
        if args.allow_legacy_mask:
            mask_source = 'legacy_seed_reconstruction'
            print('WARNING: mask not in checkpoint, using seed reconstruction')
        else:
            print('ERROR: mask not in checkpoint and --allow_legacy_mask=0')
            sys.exit(1)

    # Load state (strict=False because mask might already be set from seed)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    print(f'Mask source: {mask_source} md5={mask_md5}')

    # Save loaded keys report
    current_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    missing = current_keys - ckpt_keys
    unexpected = ckpt_keys - current_keys
    with open(os.path.join(args.save_dir, 'loaded_keys_report.txt'), 'w') as f:
        f.write(f'Checkpoint: {ckpt_path}\n')
        f.write(f'Mask in checkpoint: {mask_in_ckpt}\n')
        f.write(f'Mask source: {mask_source}\n')
        f.write(f'Missing keys: {sorted(missing)}\n')
        f.write(f'Unexpected keys: {sorted(unexpected)}\n')

    # ---- Data ----
    test_dir = os.path.expanduser(args.test_dir)
    base_ds = SHDDataset(test_dir)
    eval_ds = FixedSubsetDS(base_ds, subset_indices)

    # ---- Build perturbation function ----
    noise_fn = None
    noise_meta_keys = []

    if args.perturbation == 'clean' or (args.perturbation == 'noise' and args.noise_type == 'none'):
        def clean_fn(x, seed_idx):
            orig_count = int((x > 0).sum().item())
            orig_T = x.shape[0]
            return x, {'original_spike_count': orig_count, 'original_T': orig_T,
                       'perturbed_spike_count': orig_count, 'perturbed_T': orig_T,
                       'spike_count_delta': 0}
        noise_fn = clean_fn

    elif args.perturbation == 'noise':
        nt = args.noise_type
        if nt == 'drop':
            p = args.drop_prob
            def drop_fn(x, seed_idx):
                orig = int((x > 0).sum().item())
                px = apply_drop_noise(x, p, seed_idx)
                pert = int((px > 0).sum().item())
                return px, {'noise_type': 'drop', 'drop_prob': p,
                            'original_spike_count': orig, 'perturbed_spike_count': pert,
                            'spike_count_delta': pert - orig,
                            'original_T': x.shape[0], 'perturbed_T': x.shape[0]}
            noise_fn = drop_fn

        elif nt == 'jitter':
            k = args.jitter_bins
            def jitter_fn(x, seed_idx):
                orig = int((x > 0).sum().item())
                px = apply_jitter_noise(x, k, seed_idx)
                pert = int((px > 0).sum().item())
                return px, {'noise_type': 'jitter', 'jitter_bins': k,
                            'original_spike_count': orig, 'perturbed_spike_count': pert,
                            'spike_count_delta': pert - orig,
                            'original_T': x.shape[0], 'perturbed_T': x.shape[0]}
            noise_fn = jitter_fn

        elif nt == 'channel_dropout':
            p = args.channel_dropout_prob
            def cd_fn(x, seed_idx):
                orig = int((x > 0).sum().item())
                px = apply_channel_dropout_noise(x, p, seed_idx)
                pert = int((px > 0).sum().item())
                n_dropped = int((px.sum(dim=0) == 0).sum().item())
                return px, {'noise_type': 'channel_dropout', 'channel_dropout_prob': p,
                            'original_spike_count': orig, 'perturbed_spike_count': pert,
                            'spike_count_delta': pert - orig,
                            'channels_dropped': n_dropped,
                            'original_T': x.shape[0], 'perturbed_T': x.shape[0]}
            noise_fn = cd_fn

        elif nt == 'insert_by_count':
            r = args.insert_ratio
            def ins_fn(x, seed_idx):
                orig = int((x > 0).sum().item())
                px = apply_insert_by_count_noise(x, r, seed_idx)
                pert = int((px > 0).sum().item())
                return px, {'noise_type': 'insert_by_count', 'insert_ratio': r,
                            'original_spike_count': orig, 'perturbed_spike_count': pert,
                            'spike_count_delta': pert - orig,
                            'original_T': x.shape[0], 'perturbed_T': x.shape[0]}
            noise_fn = ins_fn

        elif nt == 'mixed':
            dp, jb, ir = args.drop_prob, args.jitter_bins, args.insert_ratio
            def mixed_fn(x, seed_idx):
                orig = int((x > 0).sum().item())
                px = apply_mixed_noise(x, dp, jb, ir, seed_idx)
                pert = int((px > 0).sum().item())
                return px, {'noise_type': 'mixed',
                            'drop_prob': dp, 'jitter_bins': jb, 'insert_ratio': ir,
                            'original_spike_count': orig, 'perturbed_spike_count': pert,
                            'spike_count_delta': pert - orig,
                            'original_T': x.shape[0], 'perturbed_T': x.shape[0]}
            noise_fn = mixed_fn

    elif args.perturbation == 'speed':
        sf = args.speed_factor
        def speed_fn(x, seed_idx):
            orig = int((x > 0).sum().item())
            orig_T = x.shape[0]
            px = apply_speed(x, sf)
            pert = int((px > 0).sum().item())
            return px, {'perturbation': 'speed', 'speed_factor': sf,
                        'original_spike_count': orig, 'perturbed_spike_count': pert,
                        'spike_count_delta': pert - orig,
                        'original_T': orig_T, 'perturbed_T': px.shape[0]}
        noise_fn = speed_fn

    # ---- Clean reference eval ----
    if args.clean_acc_reference_override is not None and args.perturbation != 'clean':
        clean_result = None
        clean_acc_ref = float(args.clean_acc_reference_override)
        print(f'Clean reference override: acc={clean_acc_ref:.4f}')
    else:
        clean_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                                  collate_fn=collate_variable_length, num_workers=args.num_workers)
        clean_result = eval_one_condition(model, clean_loader, device, use_fast_weights,
                                          args.reset_fast_state, log_fast_diag=False)
        clean_acc_ref = clean_result['test_acc']
        print(f'Clean reference: acc={clean_acc_ref:.4f}')

    # ---- Perturbed eval ----
    if args.perturbation == 'clean':
        perturbed_acc = clean_acc_ref
        perturbed_loss = clean_result['test_loss']
        n_samples = clean_result['n_samples']
        n_correct = clean_result['n_correct']
        per_sample_out = clean_result['per_sample']
    else:
        perturbed_ds = PerturbedDS(eval_ds, noise_fn)
        perturbed_loader = DataLoader(perturbed_ds, batch_size=args.batch_size, shuffle=False,
                                      collate_fn=collate_perturbed, num_workers=args.num_workers)

        # Eval on perturbed data
        model.eval()
        correct_p, total_p = 0, 0
        total_loss_p = 0.0
        per_sample_out = []
        criterion = torch.nn.CrossEntropyLoss()
        W_fast_norms_p = []; fast_ratios_p = []; branch_imb_p = []; branch_cv_p = []; spike_rates_p = []

        with torch.no_grad():
            for batch_idx, batch_data in enumerate(perturbed_loader):
                x, y, idxs, metas = batch_data
                x, y = x.to(device), y.to(device)
                B, T = x.shape[0], x.shape[1]

                # Always per_utterance reset
                model.dense_1.apply_mask()
                model.dense_1.set_neuron_state(B)
                model.dense_2.set_neuron_state(B)
                output = torch.zeros(B, 20, device=device)
                for t in range(T):
                    _, spike = model.dense_1.forward(x[:, t, :])
                    mem = model.dense_2.forward(spike)
                    if t > 10: output = output + F.softmax(mem, dim=1)

                loss = criterion(output, y)
                total_loss_p += loss.item() * B
                _, pred = torch.max(output, 1)
                correct_p += (pred == y).sum().item()
                total_p += B

                # Per-sample records
                for i in range(B):
                    meta = metas[i] if i < len(metas) else {}
                    per_sample_out.append({
                        'sample_idx': idxs[i] if i < len(idxs) else -1,
                        'true_label': int(y[i].item()),
                        'pred_label': int(pred[i].item()),
                        'correct': int(pred[i].item() == y[i].item()),
                        **meta,
                    })

                # Fast diag from last batch
                if use_fast_weights and hasattr(model.dense_1, 'W_fast'):
                    diag = model.dense_1.get_diag()
                    if diag and diag.get('W_fast_norm'):
                        W_fast_norms_p.append(float(np.mean(diag['W_fast_norm'])))
                        fast_ratios_p.append(float(np.mean(diag['fast_current_ratio'])))
                        branch_imb_p.append(float(np.mean(diag['branch_imbalance_ratio'])))
                        branch_cv_p.append(float(np.mean(diag.get('branch_cv', [0.0]))))
                        spike_rates_p.append(float(np.mean(diag['spike_rate'])))

        perturbed_acc = correct_p / total_p if total_p > 0 else 0
        perturbed_loss = total_loss_p / total_p if total_p > 0 else 0
        n_samples = total_p
        n_correct = correct_p

    acc_drop = clean_acc_ref - perturbed_acc
    relative_acc_drop = acc_drop / clean_acc_ref if clean_acc_ref > 0 else 0

    # ---- Fast diag summary ----
    W_fast_norm_mean = float(np.mean(W_fast_norms_p)) if 'W_fast_norms_p' in dir() and W_fast_norms_p else 0.0
    fast_ratio = float(np.mean(fast_ratios_p)) if 'fast_ratios_p' in dir() and fast_ratios_p else 0.0
    imb_ratio = float(np.mean(branch_imb_p)) if 'branch_imb_p' in dir() and branch_imb_p else 0.0
    branch_cv = float(np.mean(branch_cv_p)) if 'branch_cv_p' in dir() and branch_cv_p else 0.0
    sp_rate = float(np.mean(spike_rates_p)) if 'spike_rates_p' in dir() and spike_rates_p else 0.0

    # ---- Save results ----
    noise_level = ''
    if args.perturbation == 'noise':
        if args.noise_type == 'drop': noise_level = str(args.drop_prob)
        elif args.noise_type == 'jitter': noise_level = str(args.jitter_bins)
        elif args.noise_type == 'channel_dropout': noise_level = str(args.channel_dropout_prob)
        elif args.noise_type == 'insert_by_count': noise_level = str(args.insert_ratio)
        elif args.noise_type == 'mixed': noise_level = f'd{args.drop_prob}_j{args.jitter_bins}_i{args.insert_ratio}'

    speed_factor_str = str(args.speed_factor) if args.perturbation == 'speed' else ''

    with open(os.path.join(args.save_dir, 'robustness_result.csv'), 'w', newline='') as f:
        fields = ['mode', 'seed', 'checkpoint_path', 'subset_json', 'subset_size', 'device',
                  'batch_size', 'reset_fast_state', 'perturbation', 'noise_type',
                  'drop_prob', 'jitter_bins', 'channel_dropout_prob', 'insert_ratio',
                  'speed_factor', 'test_acc', 'test_loss', 'clean_acc_reference',
                  'acc_drop', 'relative_acc_drop', 'n_samples', 'n_correct',
                  'W_fast_norm_mean', 'fast_current_ratio_mean', 'spike_rate_mean',
                  'branch_imbalance_ratio_mean', 'branch_cv_mean',
                  'mask_source', 'mask_md5', 'notes']
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerow({
            'mode': args.mode, 'seed': args.seed, 'checkpoint_path': ckpt_path,
            'subset_json': args.subset_json, 'subset_size': len(subset_indices),
            'device': str(device), 'batch_size': args.batch_size,
            'reset_fast_state': args.reset_fast_state,
            'perturbation': args.perturbation, 'noise_type': args.noise_type,
            'drop_prob': args.drop_prob if args.noise_type == 'drop' else '',
            'jitter_bins': args.jitter_bins if args.noise_type == 'jitter' else '',
            'channel_dropout_prob': args.channel_dropout_prob if args.noise_type == 'channel_dropout' else '',
            'insert_ratio': args.insert_ratio if args.noise_type == 'insert_by_count' else '',
            'speed_factor': speed_factor_str,
            'test_acc': f'{perturbed_acc:.6f}', 'test_loss': f'{perturbed_loss:.6f}',
            'clean_acc_reference': f'{clean_acc_ref:.6f}', 'acc_drop': f'{acc_drop:.6f}',
            'relative_acc_drop': f'{relative_acc_drop:.6f}',
            'n_samples': n_samples, 'n_correct': n_correct,
            'W_fast_norm_mean': f'{W_fast_norm_mean:.6e}',
            'fast_current_ratio_mean': f'{fast_ratio:.6e}',
            'spike_rate_mean': f'{sp_rate:.6e}',
            'branch_imbalance_ratio_mean': f'{imb_ratio:.6e}',
            'branch_cv_mean': f'{branch_cv:.6e}',
            'mask_source': mask_source, 'mask_md5': mask_md5, 'notes': '',
        })

    # Per-sample CSV
    if per_sample_out:
        ps_fields = ['sample_idx', 'true_label', 'pred_label', 'correct',
                     'original_spike_count', 'perturbed_spike_count', 'spike_count_delta',
                     'original_T', 'perturbed_T',
                     'noise_type', 'drop_prob', 'jitter_bins', 'channel_dropout_prob', 'insert_ratio',
                     'channels_dropped', 'speed_factor']
        with open(os.path.join(args.save_dir, 'robustness_per_sample.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=ps_fields, extrasaction='ignore')
            w.writeheader()
            for r in per_sample_out:
                w.writerow(r)

    # Config eval
    eval_config = {k: str(v) if isinstance(v, (torch.device, type)) else v
                   for k, v in vars(args).items()}
    eval_config.update({'actual_mask_source': mask_source, 'actual_mask_md5': mask_md5,
                        'clean_acc_reference': clean_acc_ref})
    with open(os.path.join(args.save_dir, 'config_eval.json'), 'w') as f:
        json.dump(eval_config, f, indent=2)

    # Fast diag CSV
    if args.log_fast_diag and 'W_fast_norms_p' in dir() and W_fast_norms_p:
        with open(os.path.join(args.save_dir, 'fast_diag_robustness.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=[
                'W_fast_norm_mean', 'fast_current_ratio_mean',
                'branch_imbalance_ratio_mean', 'branch_cv_mean', 'spike_rate_mean'])
            w.writeheader()
            for i in range(len(W_fast_norms_p)):
                w.writerow({
                    'W_fast_norm_mean': f'{W_fast_norms_p[i]:.6e}',
                    'fast_current_ratio_mean': f'{fast_ratios_p[i] if i < len(fast_ratios_p) else 0:.6e}',
                    'branch_imbalance_ratio_mean': f'{branch_imb_p[i] if i < len(branch_imb_p) else 0:.6e}',
                    'branch_cv_mean': f'{branch_cv_p[i] if i < len(branch_cv_p) else 0:.6e}',
                    'spike_rate_mean': f'{spike_rates_p[i] if i < len(spike_rates_p) else 0:.6e}',
                })

    print(f'{"Perturbed" if args.perturbation != "clean" else "Clean"}: acc={perturbed_acc:.4f} '
          f'clean_ref={clean_acc_ref:.4f} drop={acc_drop:.4f} relative_drop={relative_acc_drop:.4f}')
    print('Done.')


if __name__ == '__main__':
    main()
