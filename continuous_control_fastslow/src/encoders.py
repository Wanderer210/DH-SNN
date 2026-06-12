import torch
import torch.nn as nn


class DirectCurrentEncoder(nn.Module):
    def __init__(self, obs_dim=3, input_dim=64, obs_mean=None, obs_std=None):
        super().__init__()
        self.proj = nn.Linear(obs_dim, input_dim)
        mean = torch.zeros(obs_dim) if obs_mean is None else torch.as_tensor(obs_mean).float()
        std = torch.ones(obs_dim) if obs_std is None else torch.as_tensor(obs_std).float()
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", torch.clamp(std, min=1e-6))

    def forward(self, obs):
        x = (obs - self.obs_mean) / self.obs_std
        return torch.tanh(self.proj(x))


class PopulationRateEncoder(nn.Module):
    def __init__(self, obs_dim=3, basis_per_dim=16, sigma=0.5):
        super().__init__()
        centers = torch.linspace(-2.0, 2.0, basis_per_dim)
        self.register_buffer("centers", centers)
        self.sigma = sigma
        self.obs_dim = obs_dim
        self.output_dim = obs_dim * basis_per_dim

    def forward(self, obs):
        x = obs.unsqueeze(-1)
        code = torch.exp(-0.5 * ((x - self.centers) / self.sigma) ** 2)
        return code.reshape(obs.shape[0], -1)
