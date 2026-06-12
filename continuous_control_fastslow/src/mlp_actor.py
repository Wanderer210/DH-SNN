import torch
import torch.nn as nn


class MLPActor(nn.Module):
    def __init__(self, observation_dim=3, hidden_dim=128, hidden_layers=2,
                 action_dim=1, action_limit=2.0, obs_mean=None, obs_std=None):
        super().__init__()
        self.action_limit = action_limit
        mean = torch.zeros(observation_dim) if obs_mean is None else torch.as_tensor(obs_mean).float()
        std = torch.ones(observation_dim) if obs_std is None else torch.as_tensor(obs_std).float()
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", torch.clamp(std, min=1e-6))
        layers = []
        dim = observation_dim
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(dim, hidden_dim), nn.Tanh()])
            dim = hidden_dim
        layers.append(nn.Linear(dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        x = (obs - self.obs_mean) / self.obs_std
        return self.action_limit * torch.tanh(self.net(x))

    def reset_fast_state(self, batch_size=None, device=None):
        return None

    def diagnostics_summary(self):
        return {}
