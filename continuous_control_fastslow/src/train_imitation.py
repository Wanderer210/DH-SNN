import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import ImitationDataset, compute_norm_stats
from .diagnostics import FAST_DIAG_FIELDS, average_diag
from .mlp_actor import MLPActor
from .snn_fastslow_actor import FastSlowSNNActor
from .utils import action_metrics, ensure_dir, require_cuda, set_seed, write_csv, write_json


MODES = [
    "mlp_student",
    "snn_slow_only",
    "snn_fastslow_random_mask",
    "gamma_zero_control",
    "eta_zero_control",
    "snn_fastslow_block_mask",
]


def mode_config(mode):
    if mode == "mlp_student":
        return {"kind": "mlp"}
    cfg = {
        "kind": "snn",
        "use_fast_weights": mode != "snn_slow_only",
        "gamma_fw": 0.1,
        "eta_fw": 0.001,
        "mask_type": "random",
    }
    if mode == "gamma_zero_control":
        cfg["gamma_fw"] = 0.0
    if mode == "eta_zero_control":
        cfg["eta_fw"] = 0.0
    if mode == "snn_fastslow_block_mask":
        cfg["mask_type"] = "block"
    return cfg


def build_actor(mode, stats, action_limit=2.0, **kwargs):
    cfg = mode_config(mode)
    if cfg["kind"] == "mlp":
        return MLPActor(
            observation_dim=3,
            hidden_dim=kwargs.get("hidden_dim", 128),
            hidden_layers=2,
            action_dim=1,
            action_limit=action_limit,
            obs_mean=stats["obs_mean"],
            obs_std=stats["obs_std"],
        )
    return FastSlowSNNActor(
        observation_dim=3,
        input_dim=kwargs.get("input_dim", 64),
        hidden_dim=kwargs.get("hidden_dim", 64),
        branch=kwargs.get("branch", 4),
        sim_steps=kwargs.get("sim_steps", 20),
        action_dim=1,
        action_limit=action_limit,
        use_fast_weights=cfg["use_fast_weights"],
        gamma_fw=cfg["gamma_fw"],
        eta_fw=cfg["eta_fw"],
        mask_type=cfg["mask_type"],
        obs_mean=stats["obs_mean"],
        obs_std=stats["obs_std"],
    )


def evaluate_mse(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for obs, action in loader:
            obs = obs.to(device)
            pred = model(obs).detach().cpu().numpy()
            preds.append(pred)
            targets.append(action.numpy())
    metrics = action_metrics(np.concatenate(preds), np.concatenate(targets))
    return metrics


def save_checkpoint(path, model, config, epoch, val_mse):
    state = model.state_dict()
    torch.save({
        "model_state": state,
        "config": config,
        "epoch": epoch,
        "val_mse": val_mse,
    }, path)


def train_one_mode(mode, dataset_dir, save_root, epochs=100, batch_size=256, lr=1e-3,
                   weight_decay=1e-5, grad_clip=1.0, seed=0, device="cuda",
                   action_limit=2.0):
    device_obj = require_cuda(device)
    set_seed(seed)
    dataset_dir = Path(dataset_dir)
    save_dir = Path(save_root) / mode / f"seed{seed}"
    ensure_dir(save_dir)

    stats = compute_norm_stats(dataset_dir / "pendulum_expert_train.npz")
    train_ds = ImitationDataset(dataset_dir / "pendulum_expert_train.npz")
    val_ds = ImitationDataset(dataset_dir / "pendulum_expert_val.npz")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_actor(mode, stats, action_limit=action_limit).to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    config = {
        "mode": mode,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "action_limit": action_limit,
        "obs_mean": stats["obs_mean"].tolist(),
        "obs_std": stats["obs_std"].tolist(),
        "mask_md5": model.mask_md5() if hasattr(model, "mask_md5") else "",
    }
    write_json(save_dir / "config.json", config)

    log_rows = []
    fast_rows = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        diags = []
        for obs, action in train_loader:
            obs = obs.to(device_obj)
            action = action.to(device_obj)
            optimizer.zero_grad(set_to_none=True)
            pred = model(obs)
            loss = F.mse_loss(pred, action)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
            diag = model.diagnostics_summary()
            if diag:
                diags.append(diag)
        val_metrics = evaluate_mse(model, val_loader, device_obj)
        if val_metrics["action_mse"] < best:
            best = val_metrics["action_mse"]
            save_checkpoint(save_dir / "model_best.pth", model, config, epoch, best)
        row = {
            "epoch": epoch,
            "train_mse": float(np.mean(losses)),
            "val_mse": val_metrics["action_mse"],
            "best_val_mse": best,
            "action_mae": val_metrics["action_mae"],
            "action_corr": val_metrics["action_corr"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        log_rows.append(row)
        if mode != "mlp_student":
            fast_row = {"epoch": epoch}
            fast_row.update(average_diag(diags))
            fast_rows.append(fast_row)
    save_checkpoint(save_dir / "model_final.pth", model, config, epochs, log_rows[-1]["val_mse"])
    pd.DataFrame(log_rows).to_csv(save_dir / "log.csv", index=False)
    if fast_rows:
        fields = [f for f in FAST_DIAG_FIELDS if any(f in r for r in fast_rows)]
        write_csv(save_dir / "fast_diag.csv", fast_rows, fields)
    return save_dir


def train_modes(modes, dataset_dir, save_root, **kwargs):
    outputs = {}
    for mode in modes:
        outputs[mode] = str(train_one_mode(mode, dataset_dir, save_root, **kwargs))
    return outputs
