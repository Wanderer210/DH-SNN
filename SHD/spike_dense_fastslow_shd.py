"""
SHD-compatible DH-SFNN layer with fast-slow weights.
Supports random (default) and block mask types.
"""

import torch, torch.nn as nn, json, os, sys
from torch.autograd import Variable

_PARENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'multitimescale_xor')
if _PARENT_DIR not in sys.path: sys.path.insert(0, _PARENT_DIR)

from SNN_layers.spike_dense import spike_dense_test_denri_wotanh_R
from SNN_layers.spike_neuron import mem_update_pra


class spike_dense_fastslow_shd(spike_dense_test_denri_wotanh_R):
    def __init__(self, input_dim, output_dim,
                 tau_minitializer='uniform', low_m=0, high_m=4,
                 tau_ninitializer='uniform', low_n=0, high_n=4,
                 vth=0.5, dt=1, branch=4, device='cpu', bias=True,
                 test_sparsity=False, sparsity=0.5, mask_share=1,
                 mask_type='random',
                 use_fast_weights=True, gamma_fw=0.1, eta_fw=0.001,
                 lambda_fw=0.95, rho_pre=0.9, rho_post=0.9,
                 fast_clip=1.0, disable_fast_update=False):
        self.mask_type = mask_type
        super().__init__(
            input_dim, output_dim,
            tau_minitializer=tau_minitializer, low_m=low_m, high_m=high_m,
            tau_ninitializer=tau_ninitializer, low_n=low_n, high_n=high_n,
            vth=vth, dt=dt, branch=branch, device=device, bias=bias,
            test_sparsity=test_sparsity, sparsity=sparsity, mask_share=mask_share)

        self.use_fast_weights = use_fast_weights
        self.gamma_fw, self.eta_fw, self.lambda_fw = gamma_fw, eta_fw, lambda_fw
        self.rho_pre, self.rho_post = rho_pre, rho_post
        self.fast_clip = fast_clip
        self.disable_fast_update = disable_fast_update
        self.log_diag = False; self._diag_data = None

    # ---- Mask --------------------------------------------------------
    def create_mask(self):
        input_size = self.input_dim + self.pad
        mask = torch.zeros(self.output_dim * self.branch, input_size)

        if self.mask_type == 'block':
            # Contiguous blocks: branch j gets channels [j*sz//b, (j+1)*sz//b]
            for i in range(self.output_dim // self.mask_share):
                for j in range(self.branch):
                    start = j * input_size // self.branch
                    end = (j + 1) * input_size // self.branch
                    for k in range(self.mask_share):
                        mask[(i * self.mask_share + k) * self.branch + j, start:end] = 1
        else:
            # Random permutation (original DH-SNN mask)
            for i in range(self.output_dim // self.mask_share):
                seq = torch.randperm(input_size)
                for j in range(self.branch):
                    for k in range(self.mask_share):
                        mask[(i * self.mask_share + k) * self.branch + j,
                             seq[j * input_size // self.branch:
                                  (j + 1) * input_size // self.branch]] = 1

        # Register as buffer so it is saved in state_dict and restored on load
        self.register_buffer('mask', mask.to(self.device))

    def get_mask_info(self):
        """Return dict describing which input channels each branch connects to."""
        input_size = self.input_dim + self.pad
        info = {'mask_type': self.mask_type, 'input_size': input_size,
                'branch': self.branch, 'output_dim': self.output_dim}
        for j in range(self.branch):
            row = self.mask[j, :]  # first neuron's branch j
            connected = torch.where(row > 0)[0].cpu().tolist()
            info[f'branch_{j}_n_connections'] = len(connected)
            info[f'branch_{j}_channels'] = (connected[:5], connected[-5:])  # show bounds
        return info

    # ---- State init ---------------------------------------------------
    def set_neuron_state(self, batch_size):
        super().set_neuron_state(batch_size)
        if not self.use_fast_weights: return
        device = self.dense.weight.device
        input_size = self.input_dim + self.pad
        self.W_fast = torch.zeros(batch_size, self.output_dim * self.branch,
                                  input_size, device=device)
        self.pre_trace = torch.zeros(batch_size, input_size, device=device)
        self.post_trace = torch.zeros(batch_size, self.output_dim * self.branch,
                                      device=device)
        if self.log_diag: self._init_diag()

    def _init_diag(self):
        self._diag_data = {'t': [], 'W_fast_norm': [], 'fast_current_norm': [],
            'slow_current_norm': [], 'fast_current_ratio': [], 'spike_rate': [],
            'clip_saturation': []}
        for b in range(self.branch):
            self._diag_data[f'branch_{b}_fast_ratio'] = []
        self._diag_data.update({'branch_imbalance_ratio': [], 'branch_cv': []})

    # ---- Forward ------------------------------------------------------
    def forward(self, input_spike):
        beta = torch.sigmoid(self.tau_n)
        if self.pad > 0:
            k_input = torch.cat((input_spike.float(),
                                 input_spike.new_zeros(input_spike.size(0), self.pad)), dim=1)
        else:
            k_input = input_spike.float()

        base_current = self.dense(k_input)

        if self.use_fast_weights and hasattr(self, 'W_fast'):
            fast_current = torch.bmm(self.W_fast, k_input.unsqueeze(-1)).squeeze(-1)
            total_current = base_current + self.gamma_fw * fast_current
        else:
            total_current = base_current; fast_current = torch.zeros_like(base_current)

        self.d_input = (beta * self.d_input
                        + (1 - beta) * total_current.reshape(-1, self.output_dim, self.branch))
        l_input = self.d_input.sum(dim=2)
        self.mem, self.spike = mem_update_pra(
            l_input, self.mem, self.spike, self.v_th, self.tau_m, self.dt, device=self.device)

        if self.use_fast_weights and not self.disable_fast_update and hasattr(self, 'W_fast'):
            self._hebbian_update(k_input)

        if self.log_diag and hasattr(self, 'W_fast'):
            self._collect_diag(k_input, base_current, fast_current)

        return self.mem, self.spike

    # ---- Hebbian ------------------------------------------------------
    def _hebbian_update(self, k_input):
        with torch.no_grad():
            self.pre_trace = self.rho_pre * self.pre_trace + k_input.detach()
            post_expanded = self.spike.repeat_interleave(self.branch, dim=1).detach()
            self.post_trace = self.rho_post * self.post_trace + post_expanded
            delta_W = self.eta_fw * torch.bmm(
                self.post_trace.unsqueeze(2), self.pre_trace.unsqueeze(1))
            self.W_fast = self.lambda_fw * self.W_fast + delta_W
            self.W_fast = torch.clamp(self.W_fast, -self.fast_clip, self.fast_clip)
            self.W_fast = self.W_fast * self.mask.unsqueeze(0)

    # ---- Diag ---------------------------------------------------------
    def _collect_diag(self, k_input, base_current, fast_current):
        with torch.no_grad():
            base_abs = base_current.abs().mean().item() + 1e-8
            fast_abs = fast_current.abs().mean().item() if self.use_fast_weights else 0.0

            self._diag_data['t'].append(len(self._diag_data['t']))
            self._diag_data['W_fast_norm'].append(
                self.W_fast.norm(dim=(1, 2)).mean().item() if hasattr(self, 'W_fast') else 0.0)
            self._diag_data['fast_current_norm'].append(fast_abs)
            self._diag_data['slow_current_norm'].append(base_abs)
            self._diag_data['fast_current_ratio'].append(fast_abs / base_abs if base_abs > 0 else 0)
            self._diag_data['clip_saturation'].append(
                ((self.W_fast >= self.fast_clip) | (self.W_fast <= -self.fast_clip))
                .float().mean().item() if hasattr(self, 'W_fast') else 0.0)
            self._diag_data['spike_rate'].append(self.spike.float().mean().item())

            # Branch-specific ratios
            branch_ratios = []
            for b_idx in range(self.branch):
                wf_b = self.W_fast[:, b_idx::self.branch, :]
                fb = (self.gamma_fw * torch.bmm(
                    wf_b, k_input.detach().unsqueeze(-1)).squeeze(-1)).abs().mean().item()
                br = fb / base_abs if base_abs > 0 else 0.0
                self._diag_data[f'branch_{b_idx}_fast_ratio'].append(br)
                branch_ratios.append(br)
            # Imbalance metrics
            br_arr = torch.tensor(branch_ratios)
            imb = (br_arr.max() / (br_arr.min() + 1e-8)).item()
            cv = (br_arr.std() / (br_arr.mean() + 1e-8)).item()
            self._diag_data['branch_imbalance_ratio'].append(imb)
            self._diag_data['branch_cv'].append(cv)

    def get_diag(self):
        return {k: list(v) for k, v in self._diag_data.items()} if self._diag_data else None
