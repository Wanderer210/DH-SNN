import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parents[1]


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def require_cuda(device):
    if device != "cuda":
        raise RuntimeError(f"This experiment requires --device cuda, got {device!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False")
    torch.cuda.set_device(0)
    return torch.device("cuda")


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    ensure_dir(Path(path).parent)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def append_csv(path, row, fieldnames):
    ensure_dir(Path(path).parent)
    exists = Path(path).exists()
    with Path(path).open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path, rows, fieldnames):
    ensure_dir(Path(path).parent)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def tensor_md5(tensor):
    arr = tensor.detach().cpu().numpy()
    return hashlib.md5(arr.tobytes()).hexdigest()


def npz_step_count(path):
    data = np.load(path)
    return int(data["observations"].shape[0])


def action_metrics(pred, target):
    pred = np.asarray(pred).reshape(-1)
    target = np.asarray(target).reshape(-1)
    mse = float(np.mean((pred - target) ** 2))
    mae = float(np.mean(np.abs(pred - target)))
    if pred.std() < 1e-8 or target.std() < 1e-8:
        corr = 0.0
    else:
        corr = float(np.corrcoef(pred, target)[0, 1])
    sign_acc = float(np.mean(np.sign(pred) == np.sign(target)))
    sat = float(np.mean(np.abs(pred) >= 1.95))
    return {
        "action_mse": mse,
        "action_mae": mae,
        "action_corr": corr,
        "action_sign_acc": sign_acc,
        "action_saturation_rate": sat,
    }


def smoothness(actions):
    actions = np.asarray(actions).reshape(-1)
    if len(actions) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(actions))))
