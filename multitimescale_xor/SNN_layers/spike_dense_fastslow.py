"""
DH-SFNN layer with fast-slow weights.

Extends spike_dense_test_denri_wotanh_R_xor to support batch-specific fast weights
updated via a detached Hebbian rule. The effective weight is:

    W_eff(t) = W_slow + gamma_fw * W_fast(t)

where W_slow is the original dense weight (trained by BPTT) and W_fast(t) is a
per-batch, per-timestep fast weight matrix updated via Hebbian outer product.

Fast weights are plain Python attributes (not nn.Parameter), so they are excluded
from the optimizer and state_dict.
"""

import torch
import torch.nn as nn
from torch.autograd import Variable

from SNN_layers.spike_dense import spike_dense_test_denri_wotanh_R_xor
from SNN_layers.spike_neuron import mem_update_pra


class spike_dense_fastslow(spike_dense_test_denri_wotanh_R_xor):
    """DH-SFNN layer with optional fast-slow weight mechanism.

    Inherits all mask creation, padding, tau parameter initialization, and
    dendritic integration logic from spike_dense_test_denri_wotanh_R_xor.
    Overrides set_neuron_state and forward to add fast-weight support.
    """

    def __init__(self, input_dim, output_dim,
                 tau_minitializer='uniform', low_m=0, high_m=4,
                 tau_ninitializer='uniform', low_n=0, high_n=4,
                 low_n1=2, high_n1=6, low_n2=-4, high_n2=0,
                 vth=0.5, dt=4, branch=4, device='cpu', bias=True,
                 # Fast-slow parameters -------------------------------------------------
                 use_fast_weights=True,
                 gamma_fw=0.1,
                 eta_fw=0.001,
                 lambda_fw=0.95,
                 rho_pre=0.9,
                 rho_post=0.9,
                 fast_clip=1.0,
                 disable_fast_update=False):
        """
        Args:
            input_dim (int): input dimension.
            output_dim (int): number of readout neurons.
            tau_minitializer (str): init method for tau_m.
            low_m (float): low limit for tau_m init.
            high_m (float): upper limit for tau_m init.
            tau_ninitializer (str): init method for tau_n.
            low_n (float): low limit for tau_n init.
            high_n (float): upper limit for tau_n init.
            low_n1 (float): low limit tau_n branch 1 (beneficial init).
            high_n1 (float): upper limit tau_n branch 1 (beneficial init).
            low_n2 (float): low limit tau_n branch 2 (beneficial init).
            high_n2 (float): upper limit tau_n branch 2 (beneficial init).
            vth (float): threshold.
            dt (float): time step.
            branch (int): number of dendritic branches.
            device (str or torch.device): device for state tensors.
            bias (bool): whether dense layer has bias.
            use_fast_weights (bool): enable fast-weight mechanism.
            gamma_fw (float): scaling factor for fast weight contribution.
            eta_fw (float): Hebbian learning rate.
            lambda_fw (float): fast weight decay factor (per timestep).
            rho_pre (float): pre-synaptic trace decay.
            rho_post (float): post-synaptic trace decay.
            fast_clip (float): clamp fast weights to [-fast_clip, fast_clip].
            disable_fast_update (bool): if True, allocate W_fast but never update it
                (ablation: isolates structure from learning).
        """
        super(spike_dense_fastslow, self).__init__(
            input_dim, output_dim,
            tau_minitializer=tau_minitializer,
            low_m=low_m, high_m=high_m,
            tau_ninitializer=tau_ninitializer,
            low_n=low_n, high_n=high_n,
            low_n1=low_n1, high_n1=high_n1,
            low_n2=low_n2, high_n2=high_n2,
            vth=vth, dt=dt, branch=branch,
            device=device, bias=bias,
        )

        # Fast-slow hyperparameters
        self.use_fast_weights = use_fast_weights
        self.gamma_fw = gamma_fw
        self.eta_fw = eta_fw
        self.lambda_fw = lambda_fw
        self.rho_pre = rho_pre
        self.rho_post = rho_post
        self.fast_clip = fast_clip
        self.disable_fast_update = disable_fast_update

        # Diagnostic logging (enabled via log_diag flag)
        self.log_diag = False
        self._diag_data = None

    # ------------------------------------------------------------------ #
    #  State initialisation
    # ------------------------------------------------------------------ #

    def set_neuron_state(self, batch_size):
        """Reset neuron state AND fast-weight state for a new sequence."""
        super(spike_dense_fastslow, self).set_neuron_state(batch_size)

        if not self.use_fast_weights:
            return

        device = self.dense.weight.device
        input_size = self.input_dim + self.pad   # = 40 for the default XOR task

        # Per-batch fast weight matrix  (B, out_dim*branch, input_size)
        self.W_fast = torch.zeros(batch_size, self.output_dim * self.branch,
                                  input_size, device=device)

        # Pre- / post-synaptic eligibility traces
        self.pre_trace = torch.zeros(batch_size, input_size, device=device)
        self.post_trace = torch.zeros(batch_size, self.output_dim * self.branch,
                                      device=device)

        # Reset diagnostic accumulators
        if self.log_diag:
            self._diag_data = {
                't': [], 'W_fast_norm': [], 'fast_current_ratio': [],
                'branch0_fast_ratio': [], 'branch1_fast_ratio': [],
                'clip_saturation': [], 'spike_rate': [],
            }

    # ------------------------------------------------------------------ #
    #  Forward pass
    # ------------------------------------------------------------------ #

    def forward(self, input_spike):
        """
        Args:
            input_spike: (batch_size, input_dim) binary spike tensor.

        Returns:
            mem:    (batch_size, output_dim) membrane potential.
            spike:  (batch_size, output_dim) output spikes.
        """
        # 1. Timing factor of dendritic branches
        beta = torch.sigmoid(self.tau_n)          # (output_dim, branch)

        # 2. Pad input so that input_size is divisible by branch
        if self.pad > 0:
            padding = input_spike.new_zeros(input_spike.size(0), self.pad)
            k_input = torch.cat((input_spike.float(), padding), dim=1)
        else:
            k_input = input_spike.float()

        # 3. Slow current (original dense projection, trained by BPTT)
        base_current = self.dense(k_input)        # (B, out_dim * branch)

        # 4. Fast current (batch-specific Hebbian weights)
        if self.use_fast_weights and hasattr(self, 'W_fast'):
            # bmm: (B, 32, 40) @ (B, 40, 1) -> (B, 32, 1) -> (B, 32)
            fast_current = torch.bmm(self.W_fast,
                                     k_input.unsqueeze(-1)).squeeze(-1)
            total_current = base_current + self.gamma_fw * fast_current
        else:
            total_current = base_current

        # 5. Dendritic current update (leaky integrator per branch)
        self.d_input = (beta * self.d_input
                        + (1 - beta) * total_current.reshape(
                            -1, self.output_dim, self.branch))

        # 6. Somatic summation over dendritic branches
        l_input = self.d_input.sum(dim=2, keepdim=False)   # (B, output_dim)

        # 7. LIF neuron update
        self.mem, self.spike = mem_update_pra(
            l_input, self.mem, self.spike, self.v_th,
            self.tau_m, self.dt, device=self.device)

        # 8. Hebbian fast-weight update (no gradient through this path)
        if (self.use_fast_weights
                and not self.disable_fast_update
                and hasattr(self, 'W_fast')):
            self._hebbian_update(k_input)

        # 9. Per-timestep diagnostic collection
        if self.log_diag and hasattr(self, 'W_fast') and self._diag_data is not None:
            with torch.no_grad():
                base_abs_mean = base_current.abs().mean().item() + 1e-8
                if self.use_fast_weights:
                    fast_abs_mean = (self.gamma_fw * torch.bmm(
                        self.W_fast, k_input.unsqueeze(-1)
                    ).squeeze(-1)).abs().mean().item()
                else:
                    fast_abs_mean = 0.0
                self._diag_data['t'].append(len(self._diag_data['t']))
                self._diag_data['W_fast_norm'].append(
                    self.W_fast.norm(dim=(1, 2)).mean().item())
                self._diag_data['fast_current_ratio'].append(
                    fast_abs_mean / base_abs_mean)
                # Branch-specific ratios
                wf_b0 = self.W_fast[:, 0::self.branch, :]  # branch 0 rows
                wf_b1 = self.W_fast[:, 1::self.branch, :]  # branch 1 rows
                k_flat = k_input.detach()
                fast_b0 = (self.gamma_fw * torch.bmm(
                    wf_b0, k_flat.unsqueeze(-1)).squeeze(-1)).abs().mean().item()
                fast_b1 = (self.gamma_fw * torch.bmm(
                    wf_b1, k_flat.unsqueeze(-1)).squeeze(-1)).abs().mean().item()
                self._diag_data['branch0_fast_ratio'].append(fast_b0 / base_abs_mean)
                self._diag_data['branch1_fast_ratio'].append(fast_b1 / base_abs_mean)
                self._diag_data['clip_saturation'].append(
                    ((self.W_fast >= self.fast_clip) |
                     (self.W_fast <= -self.fast_clip)).float().mean().item())
                self._diag_data['spike_rate'].append(
                    self.spike.float().mean().item())

        return self.mem, self.spike

    # ------------------------------------------------------------------ #
    #  Diagnostic data retrieval
    # ------------------------------------------------------------------ #

    def get_diag(self):
        """Return accumulated diagnostic data and reset."""
        if self._diag_data is None:
            return None
        data = {k: list(v) for k, v in self._diag_data.items()}
        # Keep accumulating — caller decides when to reset
        return data

    # ------------------------------------------------------------------ #
    #  Hebbian fast-weight update
    # ------------------------------------------------------------------ #

    def _hebbian_update(self, k_input):
        """One-step Hebbian update of W_fast (detached, no gradient)."""
        with torch.no_grad():
            # Pre-synaptic trace (EMA of input)
            self.pre_trace = (self.rho_pre * self.pre_trace
                              + k_input.detach())

            # Post-synaptic trace: expand soma spike to branch level
            # spike:       (B, output_dim)         = (B, 16)
            # post_exp:    (B, output_dim * branch) = (B, 32)
            post_expanded = self.spike.repeat_interleave(
                self.branch, dim=1).detach()
            self.post_trace = (self.rho_post * self.post_trace
                               + post_expanded)

            # Outer product per sample:
            #   post_trace.unsqueeze(2): (B, 32, 1)
            #   pre_trace.unsqueeze(1):  (B,  1, 40)
            #   bmm -> (B, 32, 40)
            delta_W = self.eta_fw * torch.bmm(
                self.post_trace.unsqueeze(2),
                self.pre_trace.unsqueeze(1))

            # Decay and accumulate
            self.W_fast = self.lambda_fw * self.W_fast + delta_W

            # Clamp
            self.W_fast = torch.clamp(self.W_fast,
                                      -self.fast_clip, self.fast_clip)

            # Enforce dendritic branch structure via mask
            # mask shape: (32, 40) -> (1, 32, 40)
            self.W_fast = self.W_fast * self.mask.unsqueeze(0)
