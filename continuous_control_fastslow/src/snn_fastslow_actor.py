import torch
import torch.nn as nn

from .encoders import DirectCurrentEncoder
from .utils import tensor_md5


class FastSlowSNNActor(nn.Module):
    def __init__(self, observation_dim=3, input_dim=64, hidden_dim=64, branch=4,
                 sim_steps=20, action_dim=1, action_limit=2.0, tau_mem=0.85,
                 use_fast_weights=True, gamma_fw=0.1, eta_fw=0.001,
                 lambda_fw=0.95, rho_pre=0.9, rho_post=0.9,
                 fast_clip=1.0, mask_type="random", obs_mean=None, obs_std=None,
                 use_fast_gate=False, gate_type="sigmoid", use_fast_norm=False,
                 gate_hidden_dim=16, log_gate_stats=True):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.branch = branch
        self.sim_steps = sim_steps
        self.action_limit = action_limit
        self.tau_mem = tau_mem
        self.use_fast_weights = bool(use_fast_weights)
        self.gamma_fw = float(gamma_fw)
        self.eta_fw = float(eta_fw)
        self.lambda_fw = float(lambda_fw)
        self.rho_pre = float(rho_pre)
        self.rho_post = float(rho_post)
        self.fast_clip = float(fast_clip)
        self.mask_type = mask_type
        self.use_fast_gate = bool(use_fast_gate)
        self.gate_type = gate_type
        self.use_fast_norm = bool(use_fast_norm)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.log_gate_stats = bool(log_gate_stats)

        self.encoder = DirectCurrentEncoder(observation_dim, input_dim, obs_mean, obs_std)
        self.slow = nn.Linear(input_dim, hidden_dim * branch)
        self.readout = nn.Linear(hidden_dim, action_dim)
        self.register_buffer("mask", self._make_mask(mask_type))
        self.fast_norm = nn.LayerNorm([branch, hidden_dim]) if self.use_fast_norm else nn.Identity()
        if self.use_fast_gate:
            self.gate_layer = nn.Sequential(
                nn.Linear(2, self.gate_hidden_dim),
                nn.Tanh(),
                nn.Linear(self.gate_hidden_dim, 1),
            )
        else:
            self.gate_layer = None

        self._W_fast = None
        self._pre_trace = None
        self._post_trace = None
        self._last_diag = {}

    def _make_mask(self, mask_type):
        mask = torch.zeros(self.branch, self.hidden_dim, self.input_dim)
        if mask_type == "block":
            for b in range(self.branch):
                start = b * self.input_dim // self.branch
                end = (b + 1) * self.input_dim // self.branch
                mask[b, :, start:end] = 1.0
        else:
            for h in range(self.hidden_dim):
                perm = torch.randperm(self.input_dim)
                for b in range(self.branch):
                    start = b * self.input_dim // self.branch
                    end = (b + 1) * self.input_dim // self.branch
                    mask[b, h, perm[start:end]] = 1.0
        return mask

    def mask_md5(self):
        return tensor_md5(self.mask)

    def reset_fast_state(self, batch_size, device):
        self._W_fast = torch.zeros(batch_size, self.branch, self.hidden_dim,
                                   self.input_dim, device=device)
        self._pre_trace = torch.zeros(batch_size, self.input_dim, device=device)
        self._post_trace = torch.zeros(batch_size, self.branch, self.hidden_dim, device=device)
        self._last_diag = {}

    def forward(self, obs, reset_state=True):
        batch_size = obs.shape[0]
        device = obs.device
        if reset_state or self._W_fast is None or self._W_fast.shape[0] != batch_size:
            self.reset_fast_state(batch_size, device)

        current = self.encoder(obs)
        mem = torch.zeros(batch_size, self.hidden_dim, device=device)
        hidden_sum = torch.zeros_like(mem)
        diag_acc = self._empty_diag()

        for _ in range(self.sim_steps):
            slow_current = self.slow(current).view(batch_size, self.branch, self.hidden_dim)
            if self.use_fast_weights:
                fast_current = torch.einsum("brhi,bi->brh", self._W_fast, current)
                fast_current_modulated, gate = self._modulate_fast_current(fast_current, mem)
                total = slow_current + fast_current_modulated
            else:
                fast_current = torch.zeros_like(slow_current)
                fast_current_modulated = torch.zeros_like(slow_current)
                gate = torch.zeros_like(slow_current)
                total = slow_current
            branch_current = total.mean(dim=1)
            mem = self.tau_mem * mem + (1.0 - self.tau_mem) * branch_current
            hidden = torch.sigmoid(5.0 * mem)
            hidden_sum = hidden_sum + hidden
            if self.use_fast_weights:
                self._hebbian_update(current, hidden)
            self._accumulate_diag(diag_acc, hidden, slow_current, fast_current,
                                  fast_current_modulated, gate)

        hidden_state = hidden_sum / float(self.sim_steps)
        action = self.action_limit * torch.tanh(self.readout(hidden_state))
        self._finalize_diag(diag_acc, action)
        return action

    def _modulate_fast_current(self, fast_current, mem):
        fast_for_injection = self.fast_norm(fast_current)
        if self.use_fast_gate:
            mem_expanded = mem.unsqueeze(1).expand(-1, self.branch, -1)
            gate_input = torch.stack([mem_expanded, fast_current], dim=-1)
            gate_logits = self.gate_layer(gate_input).squeeze(-1)
            if self.gate_type == "sigmoid":
                gate = torch.sigmoid(gate_logits)
            elif self.gate_type == "tanh":
                gate = torch.tanh(gate_logits)
            else:
                raise ValueError(f"Unsupported gate_type: {self.gate_type}")
        else:
            gate = torch.ones_like(fast_current)
        fast_current_modulated = self.gamma_fw * gate * fast_for_injection
        return fast_current_modulated, gate

    def _hebbian_update(self, current, hidden):
        with torch.no_grad():
            self._pre_trace = self.rho_pre * self._pre_trace + current.detach()
            post = hidden.detach().unsqueeze(1).expand(-1, self.branch, -1)
            self._post_trace = self.rho_post * self._post_trace + post
            delta = self.eta_fw * torch.einsum("brh,bi->brhi", self._post_trace, self._pre_trace)
            self._W_fast = self.lambda_fw * self._W_fast + delta
            self._W_fast = torch.clamp(self._W_fast, -self.fast_clip, self.fast_clip)
            self._W_fast = self._W_fast * self.mask.unsqueeze(0)

    def _empty_diag(self):
        diag = {
            "W_fast_norm": 0.0,
            "fast_current_norm": 0.0,
            "fast_current_norm_raw": 0.0,
            "fast_current_norm_modulated": 0.0,
            "slow_current_norm": 0.0,
            "fast_current_ratio": 0.0,
            "effective_fast_ratio": 0.0,
            "effective_fast_ratio_before_gate": 0.0,
            "effective_fast_ratio_after_gate": 0.0,
            "gate_mean": 0.0,
            "gate_std": 0.0,
            "gate_min": 0.0,
            "gate_max": 0.0,
            "hidden_activity_rate": 0.0,
            "branch_imbalance_ratio": 0.0,
            "branch_cv": 0.0,
        }
        for b in range(self.branch):
            diag[f"branch_{b}_fast_ratio"] = 0.0
        return diag

    def _accumulate_diag(self, diag, hidden, slow_current, fast_current,
                         fast_current_modulated, gate):
        with torch.no_grad():
            slow_abs = slow_current.abs().mean().item() + 1e-8
            fast_abs = fast_current.abs().mean().item() if self.use_fast_weights else 0.0
            fast_mod_abs = fast_current_modulated.abs().mean().item() if self.use_fast_weights else 0.0
            diag["W_fast_norm"] += self._W_fast.reshape(self._W_fast.shape[0], -1).norm(dim=1).mean().item()
            diag["fast_current_norm"] += fast_abs
            diag["fast_current_norm_raw"] += fast_abs
            diag["fast_current_norm_modulated"] += fast_mod_abs
            diag["slow_current_norm"] += slow_abs
            diag["fast_current_ratio"] += fast_abs / slow_abs
            before_gate = self.gamma_fw * fast_abs / slow_abs
            after_gate = fast_mod_abs / slow_abs
            diag["effective_fast_ratio"] += after_gate
            diag["effective_fast_ratio_before_gate"] += before_gate
            diag["effective_fast_ratio_after_gate"] += after_gate
            if self.log_gate_stats:
                diag["gate_mean"] += gate.mean().item()
                diag["gate_std"] += gate.std().item() if gate.numel() > 1 else 0.0
                diag["gate_min"] += gate.min().item()
                diag["gate_max"] += gate.max().item()
            diag["hidden_activity_rate"] += hidden.mean().item()
            branch_ratios = []
            for b in range(self.branch):
                ratio = fast_current[:, b, :].abs().mean().item() / slow_abs if self.use_fast_weights else 0.0
                diag[f"branch_{b}_fast_ratio"] += ratio
                branch_ratios.append(ratio)
            br = torch.tensor(branch_ratios)
            diag["branch_imbalance_ratio"] += (br.max() / (br.min() + 1e-8)).item() if br.numel() else 0.0
            diag["branch_cv"] += (br.std() / (br.mean() + 1e-8)).item() if br.numel() else 0.0

    def _finalize_diag(self, diag, action):
        for key in diag:
            diag[key] = float(diag[key] / max(self.sim_steps, 1))
        diag["action_mean"] = float(action.detach().mean().item())
        diag["action_std"] = float(action.detach().std().item()) if action.numel() > 1 else 0.0
        self._last_diag = diag

    def diagnostics_summary(self):
        return dict(self._last_diag)
