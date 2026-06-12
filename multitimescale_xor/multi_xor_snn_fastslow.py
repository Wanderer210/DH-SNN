#!/usr/bin/env python3
"""
Fast-Slow DH-SFNN for multi-timescale XOR task.

Supports three running modes via command-line flags:
  --use_fast_weights 0          : original DH-SNN (baseline-equivalent)
  --use_fast_weights 1          : full fast-slow weight mode
  --use_fast_weights 1 --disable_fast_update 1  : ablation (structure only)

Example usage
-------------
# Baseline-equivalent
python multi_xor_snn_fastslow.py --epochs 50 --use_fast_weights 0 --branch 2 \\
    --save_dir results_fastslow/baseline_equiv

# Fast-slow default
python multi_xor_snn_fastslow.py --epochs 50 --use_fast_weights 1 --gamma_fw 0.1 \\
    --branch 2 --save_dir results_fastslow/fastslow_default
"""

import os
import sys
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR

# ------------------------------------------------------------------ #
#  Path setup (allow running from project root or multitimescale_xor)
# ------------------------------------------------------------------ #
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from SNN_layers.spike_dense_fastslow import spike_dense_fastslow
from SNN_layers.spike_neuron import ActFun_adp

thr_func = ActFun_adp.apply


# ================================================================== #
#  Command-line arguments
# ================================================================== #

def parse_args():
    p = argparse.ArgumentParser(
        description='DH-SFNN with fast-slow weights on multi-timescale XOR')

    # ---- training --------------------------------------------------
    p.add_argument('--epochs', type=int, default=150,
                   help='number of training epochs')
    p.add_argument('--lr', type=float, default=1e-2,
                   help='learning rate')
    p.add_argument('--batch_size', type=int, default=500,
                   help='batch size')
    p.add_argument('--gpu', type=int, default=0,
                   help='GPU index (set via CUDA_VISIBLE_DEVICES)')
    p.add_argument('--seed', type=int, default=42,
                   help='random seed')

    # ---- dataset ---------------------------------------------------
    p.add_argument('--noise_rate', type=float, default=0.01,
                   help='background noise spike probability')
    p.add_argument('--time_steps', type=int, default=100,
                   help='total time steps per sequence')
    p.add_argument('--remain_time', type=int, default=5,
                   help='silent gap between signal blocks')
    p.add_argument('--coding_time', type=int, default=10,
                   help='duration of each signal presentation')
    p.add_argument('--start_time', type=int, default=10,
                   help='time steps for signal-1 presentation')

    # ---- model -----------------------------------------------------
    p.add_argument('--branch', type=int, default=2,
                   help='number of dendritic branches (1 or 2)')

    # ---- fast-slow weights -----------------------------------------
    p.add_argument('--use_fast_weights', type=int, default=1,
                   help='1: enable fast weights, 0: original DH-SNN')
    p.add_argument('--gamma_fw', type=float, default=0.1,
                   help='fast weight contribution scaling')
    p.add_argument('--eta_fw', type=float, default=0.001,
                   help='Hebbian learning rate for fast weights')
    p.add_argument('--lambda_fw', type=float, default=0.95,
                   help='fast weight decay per timestep')
    p.add_argument('--rho_pre', type=float, default=0.9,
                   help='pre-synaptic trace decay')
    p.add_argument('--rho_post', type=float, default=0.9,
                   help='post-synaptic trace decay')
    p.add_argument('--fast_clip', type=float, default=1.0,
                   help='clamp fast weights to [-fast_clip, fast_clip]')
    p.add_argument('--disable_fast_update', type=int, default=0,
                   help='1: allocate W_fast but never update (ablation)')

    # ---- I/O -------------------------------------------------------
    p.add_argument('--save_dir', type=str, default='results_fastslow',
                   help='directory for logs and model checkpoints')
    p.add_argument('--overwrite', type=int, default=0,
                   help='1: overwrite existing results directory')
    p.add_argument('--log_fast_stats', type=int, default=0,
                   help='1: log per-epoch fast-weight statistics to fast_stats.csv')
    p.add_argument('--log_fast_diag', type=int, default=0,
                   help='1: log per-timestep fast-weight diagnostics to fast_diag.csv')

    return p.parse_args()


# ================================================================== #
#  Dataset
# ================================================================== #

def get_batch(batch_size, time_steps, channel_size, noise_rate,
              start_time, coding_time, remain_time, channel_rate):
    """Generate a batch of multi-timescale XOR sequences.

    Returns
    -------
    values  : (batch_size, time_steps, channel_size*2)  bool tensor
    targets : (batch_size, time_steps)                   long tensor
    """
    label = torch.zeros(len(channel_rate), len(channel_rate)).int()
    label[1][0] = 1
    label[0][1] = 1

    n_channels_total = channel_size * 2
    values = torch.rand(batch_size, time_steps, n_channels_total,
                        requires_grad=False) <= noise_rate
    targets = torch.zeros(time_steps, batch_size, requires_grad=False).int()

    # ---- signal 1 (first `start_time` steps, channels 0..channel_size-1) ----
    init_pattern = torch.randint(len(channel_rate), size=(batch_size,))
    prob_matrix = (torch.ones(start_time, channel_size, batch_size)
                   * torch.tensor(channel_rate)[init_pattern])
    add_patterns = torch.bernoulli(prob_matrix).permute(2, 0, 1).bool()
    values[:, :start_time, :channel_size] |= add_patterns

    # ---- signal 2 (repeated blocks, channels channel_size..end) ------------
    n_blocks = (time_steps - start_time) // (coding_time + remain_time)
    for i in range(n_blocks):
        pattern = torch.randint(len(channel_rate), size=(batch_size,))
        label_t = label[init_pattern, pattern].int()
        prob = torch.tensor(channel_rate)[pattern]
        prob_matrix = torch.ones(coding_time, channel_size, batch_size) * prob
        add_patterns = torch.bernoulli(prob_matrix).permute(2, 0, 1).bool()

        t_start = start_time + i * (coding_time + remain_time) + remain_time
        t_end = start_time + (i + 1) * (coding_time + remain_time)
        values[:, t_start:t_end, channel_size:] |= add_patterns
        targets[t_start:t_end] = label_t

    return values, targets.transpose(0, 1).contiguous()


# ================================================================== #
#  Model
# ================================================================== #

class Dense_test_1layer_fastslow(nn.Module):
    """1-layer DH-SFNN with optional fast-slow weights.

    dense_1 : spike_dense_fastslow  (DH-SFNN layer)
    dense_2 : nn.Linear             (readout)
    """

    def __init__(self, input_size, hidden_dims, output_dim, args, device):
        super().__init__()
        self.start_time = args.start_time
        self.coding_time = args.coding_time
        self.remain_time = args.remain_time

        self.dense_1 = spike_dense_fastslow(
            input_size, hidden_dims,
            tau_ninitializer='uniform', low_n=2, high_n=6,
            vth=1, dt=1, branch=args.branch,
            device=device, bias=False,
            use_fast_weights=bool(args.use_fast_weights),
            gamma_fw=args.gamma_fw,
            eta_fw=args.eta_fw,
            lambda_fw=args.lambda_fw,
            rho_pre=args.rho_pre,
            rho_post=args.rho_post,
            fast_clip=args.fast_clip,
            disable_fast_update=bool(args.disable_fast_update),
        )
        self.dense_2 = nn.Linear(hidden_dims, output_dim)
        self.criterion = nn.CrossEntropyLoss()

    def init(self, batch_size):
        self.dense_1.set_neuron_state(batch_size)

    def forward(self, input_, target):
        batch_size, seq_num, input_size = input_.shape

        d2_output = torch.zeros(batch_size, seq_num, 2, device=input_.device)
        loss = torch.tensor(0.0, device=input_.device)
        total = 0
        correct = 0

        # Per-sample correctness tracking for diagnostics
        sample_correct = torch.zeros(batch_size, dtype=torch.bool, device=input_.device)

        for i in range(seq_num):
            input_x = input_[:, i, :]
            _, spike_layer1 = self.dense_1.forward(input_x)
            l2_output = self.dense_2(spike_layer1)
            d2_output[:, i, :] = l2_output

            offset = i - self.start_time
            period = self.coding_time + self.remain_time
            if offset > 0 and (offset % period) > self.remain_time:
                output = F.softmax(l2_output, dim=1)
                loss = loss + self.criterion(output, target[:, i].long())
                _, predicted = torch.max(output.data, 1)
                labels = target[:, i]
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                # Update per-sample correctness (any wrong decision → wrong)
                sample_correct = sample_correct | (predicted == labels)

        # Store for diag retrieval
        self._last_sample_correct = sample_correct

        return loss, d2_output, correct, total


# ================================================================== #
#  Training loop
# ================================================================== #

def train(model, args, device):
    log_interval = 100
    save_dir = args.save_dir

    # Handle existing results (check for log.csv, not just directory)
    csv_path = os.path.join(save_dir, 'log.csv')
    if os.path.exists(csv_path):
        if args.overwrite:
            import shutil
            shutil.rmtree(save_dir)
            print(f'Overwriting existing results: {save_dir}')
        else:
            print(f'Results already exist at {save_dir}. Use --overwrite 1 to overwrite.')
            return model
    os.makedirs(save_dir, exist_ok=True)

    # ---- optimizer (3 param groups, mirroring the original setup) ----
    base_params = [
        model.dense_2.weight,
        model.dense_2.bias,
        model.dense_1.dense.weight,
    ]
    optimizer = torch.optim.Adam([
        {'params': base_params},
        {'params': model.dense_1.tau_m, 'lr': args.lr},
        {'params': model.dense_1.tau_n, 'lr': args.lr},
    ], lr=args.lr)
    scheduler = StepLR(optimizer, step_size=50, gamma=0.1)

    # ---- CSV logger -------------------------------------------------
    csv_path = os.path.join(save_dir, 'log.csv')
    fieldnames = [
        'epoch', 'train_loss', 'train_acc', 'lr',
        'use_fast_weights', 'gamma_fw', 'eta_fw', 'lambda_fw',
        'rho_pre', 'rho_post', 'fast_clip', 'disable_fast_update',
    ]
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    # ---- Fast stats CSV logger --------------------------------------
    fast_stats_path = None
    fast_stats_fieldnames = None
    if args.log_fast_stats and args.use_fast_weights:
        fast_stats_path = os.path.join(save_dir, 'fast_stats.csv')
        fast_stats_fieldnames = [
            'epoch',
            'W_fast_abs_mean', 'W_fast_abs_max', 'W_fast_l2_norm',
            'fast_current_abs_mean', 'slow_current_abs_mean',
            'fast_to_slow_ratio', 'W_fast_clip_saturation_ratio',
            'spike_rate',
            'branch0_W_fast_abs_mean', 'branch1_W_fast_abs_mean',
        ]
        with open(fast_stats_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fast_stats_fieldnames)
            writer.writeheader()

    # ---- Diag CSV ----------------------------------------------------
    diag_csv_path = None
    if args.log_fast_diag and args.use_fast_weights:
        model.dense_1.log_diag = True
        diag_csv_path = os.path.join(save_dir, 'fast_diag.csv')
        diag_fieldnames = ['epoch', 'timestep',
                           'W_fast_norm', 'fast_current_ratio',
                           'branch0_fast_ratio', 'branch1_fast_ratio',
                           'clip_saturation', 'spike_rate']
        with open(diag_csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=diag_fieldnames)
            writer.writeheader()

    best_loss = float('inf')
    channel_rate = [0.2, 0.6]
    channel_size = 20

    for epoch in range(args.epochs):
        model.train()
        model.dense_1.apply_mask()

        train_loss_sum = 0.0
        sum_correct = 0
        sum_sample = 0

        # Fast stats accumulators (per-epoch)
        if args.log_fast_stats and args.use_fast_weights:
            fast_stats_accum = {k: 0.0 for k in fast_stats_fieldnames if k != 'epoch'}
            fast_stats_batches = 0

        for batch_idx in range(log_interval):
            model.init(args.batch_size)
            model.dense_1.apply_mask()

            data, target = get_batch(
                args.batch_size, args.time_steps, channel_size,
                args.noise_rate, args.start_time, args.coding_time,
                args.remain_time, channel_rate,
            )
            data = data.detach().to(device)
            target = target.detach().to(device)

            optimizer.zero_grad()
            loss, _, correct, total = model(data, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 20)

            train_loss_sum += loss.item()
            optimizer.step()
            sum_correct += correct
            sum_sample += total

            # Collect fast stats from the last batch of each epoch (stable state)
            if (args.log_fast_stats and args.use_fast_weights
                    and hasattr(model.dense_1, 'W_fast')
                    and batch_idx == log_interval - 1):
                d1 = model.dense_1
                with torch.no_grad():
                    wf = d1.W_fast  # (B, 32, 40)
                    wf_abs = wf.abs()
                    wf_l2 = (wf ** 2).sum(dim=(1, 2)).sqrt().mean().item()
                    wf_abs_mean = wf_abs.mean().item()
                    wf_abs_max = wf_abs.max().item()
                    # Branch 0: rows 0,2,4,...,30; Branch 1: rows 1,3,5,...,31
                    n_branch = d1.branch
                    branch0_wf = wf[:, 0::n_branch, :].abs().mean().item()
                    branch1_wf = wf[:, 1::n_branch, :].abs().mean().item()
                    # Clip saturation: fraction at ±fast_clip
                    at_clip = ((wf >= d1.fast_clip) | (wf <= -d1.fast_clip)).float().mean().item()

                    # Fast current (recompute from last forward's W_fast and a sample k_input)
                    # Use the W_fast and spike_rate from the last timestep (already in state)
                    fast_current_norm = wf_abs_mean  # proxy: W_fast norm approximates fast_current scale
                    slow_current_norm = d1.dense.weight.data.abs().mean().item()
                    ratio = (d1.gamma_fw * fast_current_norm) / (slow_current_norm + 1e-8)

                    spike_rate = d1.spike.float().mean().item()

                fast_stats_accum['W_fast_abs_mean'] += wf_abs_mean
                fast_stats_accum['W_fast_abs_max'] += wf_abs_max
                fast_stats_accum['W_fast_l2_norm'] += wf_l2
                fast_stats_accum['fast_current_abs_mean'] += fast_current_norm * d1.gamma_fw
                fast_stats_accum['slow_current_abs_mean'] += slow_current_norm
                fast_stats_accum['fast_to_slow_ratio'] += ratio
                fast_stats_accum['W_fast_clip_saturation_ratio'] += at_clip
                fast_stats_accum['spike_rate'] += spike_rate
                fast_stats_accum['branch0_W_fast_abs_mean'] += branch0_wf
                fast_stats_accum['branch1_W_fast_abs_mean'] += branch1_wf
                fast_stats_batches += 1

        if scheduler:
            scheduler.step()

        avg_loss = train_loss_sum / log_interval
        avg_acc = sum_correct / sum_sample if sum_sample > 0 else 0.0
        current_lr = optimizer.param_groups[0]['lr']

        # ---- console -------------------------------------------------
        use_fw_str = 'ON' if args.use_fast_weights else 'OFF'
        print(f'Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Acc: {avg_acc:.3f} '
              f'| LR: {current_lr:.5f} | FastW: {use_fw_str}', flush=True)

        # ---- CSV -----------------------------------------------------
        with open(csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow({
                'epoch': epoch,
                'train_loss': f'{avg_loss:.4f}',
                'train_acc': f'{avg_acc:.3f}',
                'lr': f'{current_lr:.5e}',
                'use_fast_weights': int(args.use_fast_weights),
                'gamma_fw': args.gamma_fw,
                'eta_fw': args.eta_fw,
                'lambda_fw': args.lambda_fw,
                'rho_pre': args.rho_pre,
                'rho_post': args.rho_post,
                'fast_clip': args.fast_clip,
                'disable_fast_update': int(args.disable_fast_update),
            })

        # ---- fast stats CSV ------------------------------------------
        if fast_stats_path is not None and fast_stats_batches > 0:
            with open(fast_stats_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fast_stats_fieldnames)
                row = {'epoch': epoch}
                for k in fast_stats_fieldnames:
                    if k != 'epoch':
                        row[k] = f'{fast_stats_accum[k] / fast_stats_batches:.6e}'
                writer.writerow(row)

        # ---- diag CSV (collect from last batch of epoch) --------------
        if diag_csv_path is not None and hasattr(model.dense_1, 'get_diag'):
            diag = model.dense_1.get_diag()
            if diag is not None and len(diag.get('t', [])) > 0:
                with open(diag_csv_path, 'a', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=diag_fieldnames)
                    for idx in range(len(diag['t'])):
                        row = {'epoch': epoch, 'timestep': diag['t'][idx]}
                        for k in diag_fieldnames:
                            if k not in ('epoch', 'timestep'):
                                row[k] = f'{diag[k][idx]:.6e}'
                        writer.writerow(row)

        # ---- checkpoint -----------------------------------------------
        if avg_loss < best_loss:
            best_loss = avg_loss
            ckpt_path = os.path.join(
                save_dir,
                f'best_model_epoch{epoch}_loss{avg_loss:.4f}.pth')
            torch.save(model.state_dict(), ckpt_path)

    return model


# ================================================================== #
#  Main
# ================================================================== #

def main():
    args = parse_args()

    # ---- seed -------------------------------------------------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- device -----------------------------------------------------
    device = torch.device(
        f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Seed: {args.seed}')

    # ---- model ------------------------------------------------------
    input_size = 40   # channel_size * 2  (hard-coded for XOR task)
    hidden_dims = 16
    output_dim = 2

    model = Dense_test_1layer_fastslow(
        input_size, hidden_dims, output_dim, args, device)
    model.to(device)

    # ---- info -------------------------------------------------------
    print(f'Fast weights      : {"ENABLED" if args.use_fast_weights else "DISABLED"}')
    if args.use_fast_weights:
        print(f'  gamma_fw        : {args.gamma_fw}')
        print(f'  eta_fw          : {args.eta_fw}')
        print(f'  lambda_fw       : {args.lambda_fw}')
        print(f'  rho_pre         : {args.rho_pre}')
        print(f'  rho_post        : {args.rho_post}')
        print(f'  fast_clip       : {args.fast_clip}')
        print(f'  fast_update     : {"DISABLED (ablation)" if args.disable_fast_update else "ENABLED"}')
    print(f'Branch            : {args.branch}')
    print(f'Noise rate        : {args.noise_rate}')
    print(f'Time steps        : {args.time_steps}')
    print(f'Remain time       : {args.remain_time}')
    print(f'Coding time       : {args.coding_time}')
    print(f'Save dir          : {args.save_dir}')
    print(f'Epochs            : {args.epochs}')
    print(f'Learning rate     : {args.lr}')
    print('-' * 60)

    # ---- train ------------------------------------------------------
    train(model, args, device)


if __name__ == '__main__':
    main()
