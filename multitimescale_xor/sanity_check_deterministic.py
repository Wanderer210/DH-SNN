#!/usr/bin/env python3
"""
Deterministic sanity check for fast-slow weights.

Verifies that gamma=0, eta=0, and disable_fast_update produce IDENTICAL
outputs to baseline mode, and that W_fast is correctly reset each batch.

Rigorous checks:
  1. Same model init, same data → same logits/loss/acc
  2. W_fast = 0 at start of every batch
  3. W_fast does NOT leak across batches
"""

import sys, os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from SNN_layers.spike_dense_fastslow import spike_dense_fastslow
from SNN_layers.spike_neuron import mem_update_pra

# ------------------------------------------------------------------ #
#  Deterministic data generation
# ------------------------------------------------------------------ #

def make_fixed_batch(batch_size=128, time_steps=100, device='cpu'):
    """Generate a fixed deterministic batch using fixed seed."""
    torch.manual_seed(0)
    np.random.seed(0)

    channel_size = 20
    channel_rate = [0.2, 0.6]
    noise_rate = 0.01
    start_time = 10
    coding_time = 10
    remain_time = 5

    label = torch.zeros(2, 2).int()
    label[1][0] = 1
    label[0][1] = 1

    n_ch = channel_size * 2
    values = torch.rand(batch_size, time_steps, n_ch) <= noise_rate
    targets = torch.zeros(time_steps, batch_size).int()

    init_pattern = torch.randint(2, size=(batch_size,))
    prob_matrix = (torch.ones(start_time, channel_size, batch_size)
                   * torch.tensor(channel_rate)[init_pattern])
    add_patterns = torch.bernoulli(prob_matrix).permute(2, 0, 1).bool()
    values[:, :start_time, :channel_size] |= add_patterns

    n_blocks = (time_steps - start_time) // (coding_time + remain_time)
    for i in range(n_blocks):
        pattern = torch.randint(2, size=(batch_size,))
        label_t = label[init_pattern, pattern].int()
        prob = torch.tensor(channel_rate)[pattern]
        prob_matrix = torch.ones(coding_time, channel_size, batch_size) * prob
        add_patterns = torch.bernoulli(prob_matrix).permute(2, 0, 1).bool()
        t_start = start_time + i * (coding_time + remain_time) + remain_time
        t_end = start_time + (i + 1) * (coding_time + remain_time)
        values[:, t_start:t_end, channel_size:] |= add_patterns
        targets[t_start:t_end] = label_t

    return (values.to(device),
            targets.transpose(0, 1).contiguous().to(device).long())


# ------------------------------------------------------------------ #
#  Models
# ------------------------------------------------------------------ #

class TestModel(nn.Module):
    """Minimal 1-layer DH-SFNN for testing."""
    def __init__(self, use_fw, gamma, eta, disable_update, device):
        super().__init__()
        self.start_time = 10
        self.coding_time = 10
        self.remain_time = 5

        self.dense_1 = spike_dense_fastslow(
            40, 16, tau_ninitializer='uniform', low_n=2, high_n=6,
            vth=1, dt=1, branch=2, device=device, bias=False,
            use_fast_weights=use_fw,
            gamma_fw=gamma, eta_fw=eta, lambda_fw=0.95,
            rho_pre=0.9, rho_post=0.9, fast_clip=1.0,
            disable_fast_update=disable_update,
        )
        self.dense_2 = nn.Linear(16, 2)

    def init(self, bs):
        self.dense_1.set_neuron_state(bs)

    def forward(self, input_, target):
        B, T, _ = input_.shape
        all_l2 = []
        for i in range(T):
            _, spike = self.dense_1.forward(input_[:, i, :])
            l2 = self.dense_2(spike)
            all_l2.append(l2)
        logits = torch.stack(all_l2, dim=1)   # (B, T, 2)

        # Compute loss on decision timesteps (same logic as training)
        loss = torch.tensor(0.0, device=input_.device)
        correct = 0; total = 0
        for i in range(T):
            offset = i - self.start_time
            period = self.coding_time + self.remain_time
            if offset > 0 and (offset % period) > self.remain_time:
                out = F.softmax(logits[:, i, :], dim=1)
                loss = loss + F.cross_entropy(out, target[:, i].long())
                _, pred = torch.max(out, 1)
                correct += (pred == target[:, i]).sum().item()
                total += target.size(0)
        return logits, loss, correct, total


# ------------------------------------------------------------------ #
#  Main test
# ------------------------------------------------------------------ #

def main():
    device = torch.device('cpu')  # CPU for determinism
    print(f'Device: {device}')
    batch_size = 64
    time_steps = 50  # shorter for quick test
    print(f'Batch size: {batch_size}, time steps: {time_steps}')

    # Generate fixed data once
    data, target = make_fixed_batch(batch_size, time_steps, device)
    print(f'Data: {data.shape}, Target: {target.shape}')

    all_pass = True
    RTOL = 1e-5

    # ---- Test 1: Model initialisation determinism ------------------
    print('\n' + '=' * 60)
    print('TEST 1: Model init determinism')
    print('=' * 60)
    torch.manual_seed(42)
    m1 = TestModel(True, 0.0, 0.0, False, device)
    torch.manual_seed(42)
    m2 = TestModel(True, 0.0, 0.0, False, device)

    w1 = m1.dense_1.dense.weight.data.clone()
    w2 = m2.dense_1.dense.weight.data.clone()
    assert torch.allclose(w1, w2), 'Model params differ!'
    print('  PASS: Model params identical with same seed')

    # ---- Test 2: Baseline vs gamma_zero -----------------------------
    print('\n' + '=' * 60)
    print('TEST 2: Baseline vs gamma=0 vs eta=0 vs ablation')
    print('=' * 60)

    torch.manual_seed(42)
    m_baseline = TestModel(False, 0.1, 0.001, False, device)
    torch.manual_seed(42)
    m_gamma0 = TestModel(True, 0.0, 0.001, False, device)
    torch.manual_seed(42)
    m_eta0 = TestModel(True, 0.1, 0.0, False, device)
    torch.manual_seed(42)
    m_abl = TestModel(True, 0.1, 0.001, True, device)

    n_batches = 3
    for b in range(n_batches):
        m_baseline.init(batch_size); m_baseline.dense_1.apply_mask()
        m_gamma0.init(batch_size); m_gamma0.dense_1.apply_mask()
        m_eta0.init(batch_size); m_eta0.dense_1.apply_mask()
        m_abl.init(batch_size); m_abl.dense_1.apply_mask()

        with torch.no_grad():
            logits_b, loss_b, corr_b, tot_b = m_baseline(data, target)
            logits_g, loss_g, corr_g, tot_g = m_gamma0(data, target)
            logits_e, loss_e, corr_e, tot_e = m_eta0(data, target)
            logits_a, loss_a, corr_a, tot_a = m_abl(data, target)

        # Compare logits
        ok = torch.allclose(logits_b, logits_g, rtol=RTOL)
        print(f'  Batch {b}: baseline vs gamma=0  logits: {"PASS" if ok else "FAIL"} ({logits_b.abs().mean():.4f} vs {logits_g.abs().mean():.4f})')
        if not ok: all_pass = False

        ok = torch.allclose(logits_b, logits_e, rtol=RTOL)
        print(f'  Batch {b}: baseline vs eta=0    logits: {"PASS" if ok else "FAIL"}')
        if not ok: all_pass = False

        ok = torch.allclose(logits_b, logits_a, rtol=RTOL)
        print(f'  Batch {b}: baseline vs ablation logits: {"PASS" if ok else "FAIL"}')
        if not ok: all_pass = False

        # Compare loss
        print(f'  Batch {b}: loss: baseline={loss_b.item():.6f} gamma0={loss_g.item():.6f} eta0={loss_e.item():.6f} abl={loss_a.item():.6f}')
        ok = (abs(loss_b.item() - loss_g.item()) < RTOL and
              abs(loss_b.item() - loss_e.item()) < RTOL and
              abs(loss_b.item() - loss_a.item()) < RTOL)
        print(f'  Batch {b}: loss match: {"PASS" if ok else "FAIL"}')
        if not ok: all_pass = False

    # ---- Test 3: W_fast reset ----------------------------------------
    print('\n' + '=' * 60)
    print('TEST 3: W_fast reset each batch')
    print('=' * 60)

    # Use vth=0.1 (very excitable) so that random weights produce spikes
    class ExcitableModel(nn.Module):
        def __init__(self, use_fw, gamma, eta, disable_update, device):
            super().__init__()
            self.start_time = 10; self.coding_time = 10; self.remain_time = 5
            self.dense_1 = spike_dense_fastslow(
                40, 16, tau_ninitializer='uniform', low_n=2, high_n=6,
                vth=0.1, dt=1, branch=2, device=device, bias=False,
                use_fast_weights=use_fw, gamma_fw=gamma, eta_fw=eta,
                lambda_fw=0.95, rho_pre=0.9, rho_post=0.9, fast_clip=1.0,
                disable_fast_update=disable_update)
            self.dense_2 = nn.Linear(16, 2)
        def init(self, bs): self.dense_1.set_neuron_state(bs)
        def forward(self, input_, target):
            B, T, _ = input_.shape
            for i in range(T):
                _, spike = self.dense_1.forward(input_[:, i, :])
            return self.dense_1.W_fast.clone() if hasattr(self.dense_1, 'W_fast') else None

    torch.manual_seed(42)
    m_fw = ExcitableModel(True, 0.1, 0.001, False, device)
    for b in range(n_batches):
        m_fw.init(batch_size)
        wf_before = m_fw.dense_1.W_fast.clone()
        wf_sum_before = wf_before.abs().sum().item()

        ok = wf_sum_before < 1e-10
        print(f'  Batch {b}: W_fast zero before forward: {"PASS" if ok else "FAIL"} (sum={wf_sum_before:.2e})')
        if not ok: all_pass = False

        m_fw.dense_1.apply_mask()
        with torch.no_grad():
            m_fw(data, target)

        wf_after = m_fw.dense_1.W_fast.clone()
        wf_sum_after = wf_after.abs().sum().item()

        ok = wf_sum_after > 1e-10
        print(f'  Batch {b}: W_fast non-zero after forward: {"PASS" if ok else "FAIL"} (sum={wf_sum_after:.6e})')
        if not ok: all_pass = False

    # ---- Test 4: W_fast no cross-batch leakage -----------------------
    print('\n' + '=' * 60)
    print('TEST 4: W_fast no cross-batch leakage')
    print('=' * 60)

    torch.manual_seed(42)
    m_fw2 = ExcitableModel(True, 0.1, 0.001, False, device)
    # Run several batches
    for b in range(3):
        m_fw2.init(batch_size)
        m_fw2.dense_1.apply_mask()
        with torch.no_grad():
            m_fw2(data, target)
    # Now start a new batch — W_fast must be zero
    m_fw2.init(batch_size)
    wf_before_extra = m_fw2.dense_1.W_fast.abs().sum().item()
    ok = wf_before_extra < 1e-10
    print(f'  W_fast zero at new batch start: {"PASS" if ok else "FAIL"} (sum={wf_before_extra:.2e})')
    if not ok: all_pass = False

    m_fw2.dense_1.apply_mask()
    with torch.no_grad():
        m_fw2(data, target)
    wf_after_extra = m_fw2.dense_1.W_fast.abs().sum().item()
    print(f'  W_fast after forward (repeat): sum={wf_after_extra:.6e}')
    ok = wf_after_extra > 1e-10
    print(f'  W_fast non-zero after forward (repeat): {"PASS" if ok else "FAIL"}')
    if not ok: all_pass = False

    # ---- Final result ------------------------------------------------
    print('\n' + '=' * 60)
    if all_pass:
        print('ALL TESTS PASSED')
    else:
        print('SOME TESTS FAILED')
    print('=' * 60)
    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
