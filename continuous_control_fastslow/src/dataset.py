from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ImitationDataset(Dataset):
    def __init__(self, path):
        data = np.load(path)
        self.observations = torch.from_numpy(data["observations"]).float()
        self.actions = torch.from_numpy(data["expert_actions"]).float()

    def __len__(self):
        return self.observations.shape[0]

    def __getitem__(self, idx):
        return self.observations[idx], self.actions[idx]


def load_npz_arrays(path):
    data = np.load(Path(path))
    return {k: data[k] for k in data.files}


def compute_norm_stats(dataset_path):
    data = np.load(dataset_path)
    obs = data["observations"]
    actions = data["expert_actions"]
    return {
        "obs_mean": obs.mean(axis=0).astype(np.float32),
        "obs_std": (obs.std(axis=0) + 1e-6).astype(np.float32),
        "action_mean": actions.mean(axis=0).astype(np.float32),
        "action_std": (actions.std(axis=0) + 1e-6).astype(np.float32),
    }
