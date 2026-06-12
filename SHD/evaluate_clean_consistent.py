#!/usr/bin/env python3
"""
Unified clean evaluation protocol.
Loads a trained checkpoint, evaluates on a fixed test subset with controlled settings.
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
#  Dataset (same as main_dense_fastslow.py)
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
    """Wrapper that only exposes selected indices in fixed order."""
    def __init__(self, base_ds, indices):
        self.base = base_ds
        self.indices = indices
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        return self.base[self.indices[idx]]


# ====================================================================
#  Model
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

    def forward(self, x):
        B, T, D = x.shape
        self.dense_1.set_neuron_state(B); self.dense_2.set_neuron_state(B)
        output = torch.zeros(B, 20, device=x.device)
        for t in range(T):
            _, spike = self.dense_1.forward(x[:, t, :])
            mem = self.dense_2.forward(spike)
            if t > 10: output = output + F.softmax(mem, dim=1)
        return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_dir', type=str, required=True)
    parser.add_argument('--mode', type=str, default='unknown')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--test_dir', type=str, default=os.path.expanduser('~/zhaoyue/DH-SNN-main/data/SHD/test_1ms'))
    parser.add_argument('--subset_json', type=str, required=True)
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--reset_fast_state', type=str, default='per_utterance',
                        choices=['per_utterance', 'carry_all'])
    parser.add_argument('--load_mask_from_checkpoint', type=int, default=1)
    parser.add_argument('--fallback_reconstruct_mask', type=int, default=1)
    parser.add_argument('--log_fast_diag', type=int, default=0)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # ---- Device ----
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested with --device cuda, but torch.cuda.is_available() is False')
    if args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.gpu_id}')
        torch.cuda.set_device(device)
        if args.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    # ---- Load subset ----
    with open(args.subset_json) as f:
        subset_info = json.load(f)
    subset_indices = subset_info['selected_indices']
    subset_size = len(subset_indices)
    print(f'Subset: {args.subset_json} ({subset_size} samples)')

    # ---- Load config from checkpoint_dir to get model params ----
    config_path = os.path.join(args.checkpoint_dir, 'config.json')
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
    else:
        cfg = {}
    use_fast_weights = bool(cfg.get('use_fast_weights', 1))
    mask_type = cfg.get('mask_type', 'random')
    gamma_fw = cfg.get('gamma_fw', 0.1)
    eta_fw = cfg.get('eta_fw', 0.001)
    disable_fast_update = bool(cfg.get('disable_fast_update', 0))

    # ---- Create model ----
    # Set seed before creating model to ensure consistent mask if we need to reconstruct
    torch.manual_seed(cfg.get('seed', args.seed))
    np.random.seed(cfg.get('seed', args.seed))
    random.seed(cfg.get('seed', args.seed))

    model = SHDModel(
        input_dim=700, hidden_dim=64, num_classes=20, branch=cfg.get('branch', 4), device=device,
        mask_type=mask_type, use_fast_weights=use_fast_weights,
        gamma_fw=gamma_fw, eta_fw=eta_fw,
        lambda_fw=cfg.get('lambda_fw', 0.95),
        rho_pre=cfg.get('rho_pre', 0.9), rho_post=cfg.get('rho_post', 0.9),
        fast_clip=cfg.get('fast_clip', 1.0), disable_fast_update=disable_fast_update)

    # ---- Load checkpoint ----
    ckpt_path = None
    for candidate in ['model_best.pth', 'model_final.pth', 'model_last.pth']:
        p = os.path.join(args.checkpoint_dir, candidate)
        if os.path.exists(p):
            ckpt_path = p
            break

    if ckpt_path is None:
        print(f'ERROR: No checkpoint found in {args.checkpoint_dir}')
        sys.exit(1)
    print(f'Loading checkpoint: {ckpt_path}')

    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    current_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    missing = current_keys - ckpt_keys
    unexpected = ckpt_keys - current_keys

    # Write keys report
    with open(os.path.join(args.save_dir, 'loaded_keys_report.txt'), 'w') as f:
        f.write(f'Checkpoint: {ckpt_path}\n')
        f.write(f'Missing keys: {sorted(missing)}\n')
        f.write(f'Unexpected keys: {sorted(unexpected)}\n')
        f.write(f'Total checkpoint keys: {len(ckpt_keys)}\n')
        f.write(f'Total model keys: {len(current_keys)}\n')

    # Check mask situation
    mask_source = 'no_mask_needed'
    mask_md5 = ''
    mask_shape = ''
    mask_sum = 0
    mask_type_actual = ''
    branch_info = {}

    if use_fast_weights or mask_type in ('random', 'block'):
        if 'dense_1.mask' in state:
            # Mask is in checkpoint (register_buffer)
            mask_source = 'checkpoint_buffer'
            ckpt_mask = state['dense_1.mask']
            mask_md5 = hashlib.md5(ckpt_mask.cpu().numpy().tobytes()).hexdigest()
            mask_shape = str(list(ckpt_mask.shape))
            mask_sum = int(ckpt_mask.sum().item())
        elif args.fallback_reconstruct_mask:
            # Reconstruct from seed + mask_info.json
            mask_source = 'legacy_seed_reconstruction'
            mask_info_path = os.path.join(args.checkpoint_dir, 'mask_info.json')
            print(f'  WARNING: mask not in checkpoint, reconstructing from seed+mask_info')
            # The mask was already created in __init__ via create_mask() with the seed we set
            ckpt_mask = model.dense_1.mask
            mask_md5 = hashlib.md5(ckpt_mask.cpu().numpy().tobytes()).hexdigest()
            mask_shape = str(list(ckpt_mask.shape))
            mask_sum = int(ckpt_mask.sum().item())
        else:
            mask_source = 'missing'
            print('  ERROR: mask not in checkpoint and reconstruction disabled')
    else:
        # Baseline has no fast weights, mask still exists for DH-SNN
        if 'dense_1.mask' in state:
            mask_source = 'checkpoint_buffer'
            ckpt_mask = state['dense_1.mask']
            mask_md5 = hashlib.md5(ckpt_mask.cpu().numpy().tobytes()).hexdigest()
            mask_shape = str(list(ckpt_mask.shape))
            mask_sum = int(ckpt_mask.sum().item())

    # Get branch info
    if hasattr(model.dense_1, 'mask') and model.dense_1.mask is not None:
        mask_type_actual = mask_type
        m = model.dense_1.mask
        for j in range(cfg.get('branch', 4)):
            branch_info[f'branch_{j}_active_inputs'] = int(m[j, :].sum().item())

    # Load state dict
    # Remove mask from state if we're using reconstructed mask (don't overwrite)
    state_to_load = state
    if mask_source == 'legacy_seed_reconstruction' and 'dense_1.mask' in state:
        reconstructed_mask = model.dense_1.mask.clone()
        model.load_state_dict(state, strict=False)
        # Restore reconstructed mask
        model.dense_1.mask = torch.nn.Parameter(reconstructed_mask, requires_grad=False)
        # Re-register as buffer
        model.dense_1.register_buffer('mask', reconstructed_mask.to(device))
    else:
        model.load_state_dict(state, strict=(len(missing) == 0 or missing == set()))

    model.to(device)
    model.eval()

    # Verify mask after loading
    mask_loaded_ok = True
    if mask_source == 'checkpoint_buffer':
        loaded_mask = model.dense_1.mask
        if hasattr(ckpt_mask, 'to'):
            ckpt_mask_dev = ckpt_mask.to(loaded_mask.device)
            if not torch.allclose(loaded_mask, ckpt_mask_dev):
                mask_loaded_ok = False
                print('  ERROR: loaded mask != checkpoint mask!')

    # ---- Data ----
    test_dir = os.path.expanduser(args.test_dir)
    test_ds = SHDDataset(test_dir)
    eval_ds = FixedSubsetDS(test_ds, subset_indices)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_variable_length, num_workers=args.num_workers)

    # ---- Evaluate ----
    criterion = torch.nn.CrossEntropyLoss()
    correct, total = 0, 0
    total_loss = 0.0
    per_sample_results = []
    fast_diag_rows = []

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(eval_loader):
            x, y = x.to(device), y.to(device)

            # Reset fast state if needed
            if args.reset_fast_state == 'per_utterance' or batch_idx == 0:
                model.dense_1.apply_mask()
                B, T = x.shape[0], x.shape[1]
                model.dense_1.set_neuron_state(B)
                model.dense_2.set_neuron_state(B)
                output = torch.zeros(B, 20, device=device)
                for t in range(T):
                    _, spike = model.dense_1.forward(x[:, t, :])
                    mem = model.dense_2.forward(spike)
                    if t > 10: output = output + F.softmax(mem, dim=1)
            else:
                # carry_all: don't reset state
                model.dense_1.apply_mask()
                B, T = x.shape[0], x.shape[1]
                # Re-init neuron state but keep W_fast
                dense1_device = model.dense_1.dense.weight.device
                model.dense_1.mem = torch.zeros(B, model.dense_1.output_dim, model.dense_1.branch, device=dense1_device)
                model.dense_1.spike = torch.zeros(B, model.dense_1.output_dim, model.dense_1.branch, device=dense1_device)
                model.dense_1.d_input = torch.zeros(B, model.dense_1.output_dim, model.dense_1.branch, device=dense1_device)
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

            # Per-sample
            for i in range(B):
                sample_idx = batch_idx * args.batch_size + i
                if sample_idx < len(subset_indices):
                    per_sample_results.append({
                        'sample_idx': subset_indices[sample_idx],
                        'filename': subset_info['selected_filenames'][sample_idx] if sample_idx < len(subset_info['selected_filenames']) else '',
                        'true_label': int(y[i].item()),
                        'pred_label': int(pred[i].item()),
                        'correct': int(pred[i].item() == y[i].item()),
                    })

    # ---- Fast diag ----
    W_fast_norm_mean = 0.0
    fast_current_ratio_mean = 0.0
    branch_imbalance_ratio_mean = 0.0
    branch_cv_mean = 0.0
    spike_rate_mean = 0.0

    if use_fast_weights and hasattr(model.dense_1, 'W_fast'):
        diag = model.dense_1.get_diag()
        if diag and diag.get('W_fast_norm'):
            W_fast_norm_mean = float(np.mean(diag['W_fast_norm']))
            fast_current_ratio_mean = float(np.mean(diag['fast_current_ratio']))
            branch_imbalance_ratio_mean = float(np.mean(diag['branch_imbalance_ratio']))
            branch_cv_mean = float(np.mean(diag.get('branch_cv', [0.0])))
            spike_rate_mean = float(np.mean(diag['spike_rate']))

    # ---- Results ----
    test_acc = correct / total if total > 0 else 0
    test_loss = total_loss / total if total > 0 else 0

    print(f'Clean eval: acc={test_acc:.4f} loss={test_loss:.4f} n={total} correct={correct}')
    print(f'Mask source: {mask_source} md5={mask_md5}')

    # Save config_eval.json
    eval_config = {k: str(v) if isinstance(v, (torch.device, type)) else v
                   for k, v in vars(args).items()}
    eval_config.update({'actual_mask_source': mask_source, 'actual_mask_md5': mask_md5,
                        'actual_mask_loaded_ok': mask_loaded_ok})
    with open(os.path.join(args.save_dir, 'config_eval.json'), 'w') as f:
        json.dump(eval_config, f, indent=2)

    # Save clean_result.csv
    with open(os.path.join(args.save_dir, 'clean_result.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=[
            'mode', 'seed', 'checkpoint_dir', 'checkpoint_path', 'subset_json',
            'subset_size', 'device', 'batch_size', 'reset_fast_state',
            'test_acc', 'test_loss', 'n_samples', 'n_correct',
            'W_fast_norm_mean', 'fast_current_ratio_mean', 'spike_rate_mean',
            'branch_imbalance_ratio_mean', 'branch_cv_mean',
            'mask_source', 'mask_md5', 'notes'])
        w.writeheader()
        notes = ''
        if missing: notes += f'missing_keys:{",".join(sorted(missing))};'
        if unexpected: notes += f'unexpected_keys:{",".join(sorted(unexpected))};'
        w.writerow({
            'mode': args.mode, 'seed': args.seed,
            'checkpoint_dir': args.checkpoint_dir, 'checkpoint_path': ckpt_path,
            'subset_json': args.subset_json, 'subset_size': subset_size,
            'device': str(device), 'batch_size': args.batch_size,
            'reset_fast_state': args.reset_fast_state,
            'test_acc': f'{test_acc:.6f}', 'test_loss': f'{test_loss:.6f}',
            'n_samples': total, 'n_correct': correct,
            'W_fast_norm_mean': f'{W_fast_norm_mean:.6e}',
            'fast_current_ratio_mean': f'{fast_current_ratio_mean:.6e}',
            'spike_rate_mean': f'{spike_rate_mean:.6e}',
            'branch_imbalance_ratio_mean': f'{branch_imbalance_ratio_mean:.6e}',
            'branch_cv_mean': f'{branch_cv_mean:.6e}',
            'mask_source': mask_source, 'mask_md5': mask_md5, 'notes': notes,
        })

    # Save per_sample
    if per_sample_results:
        with open(os.path.join(args.save_dir, 'clean_per_sample.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['sample_idx', 'filename', 'true_label', 'pred_label', 'correct'])
            w.writeheader()
            for r in per_sample_results:
                w.writerow(r)

    # Save fast_diag_clean.csv
    if args.log_fast_diag and use_fast_weights and hasattr(model.dense_1, 'get_diag'):
        diag = model.dense_1.get_diag()
        if diag and diag.get('t'):
            with open(os.path.join(args.save_dir, 'fast_diag_clean.csv'), 'w', newline='') as f:
                keys = sorted(diag.keys())
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for i in range(len(diag['t'])):
                    w.writerow({k: diag[k][i] for k in keys})

    # Mask check CSV
    with open(os.path.join(args.save_dir, 'mask_check.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=[
            'mode', 'seed', 'mask_source', 'mask_shape', 'mask_sum', 'mask_md5',
            'mask_type', 'branch_0_active_inputs', 'branch_1_active_inputs',
            'branch_2_active_inputs', 'branch_3_active_inputs',
            'mask_loaded_successfully', 'notes'])
        w.writeheader()
        w.writerow({
            'mode': args.mode, 'seed': args.seed,
            'mask_source': mask_source, 'mask_shape': mask_shape, 'mask_sum': mask_sum,
            'mask_md5': mask_md5, 'mask_type': mask_type_actual,
            **{f'branch_{j}_active_inputs': branch_info.get(f'branch_{j}_active_inputs', '')
               for j in range(cfg.get('branch', 4))},
            'mask_loaded_successfully': mask_loaded_ok,
            'notes': '' if mask_loaded_ok else 'MASK_MISMATCH'
        })

    print('Done.')


if __name__ == '__main__':
    main()
