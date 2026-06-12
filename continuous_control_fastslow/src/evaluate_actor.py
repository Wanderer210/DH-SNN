from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import compute_norm_stats, load_npz_arrays
from .envs import make_env
from .expert_policy import load_expert
from .train_imitation import build_actor
from .utils import action_metrics, ensure_dir, require_cuda, set_seed, smoothness, write_json


def load_actor(mode, ckpt_path, train_dataset_path, device="cuda"):
    device_obj = require_cuda(device)
    ckpt = torch.load(ckpt_path, map_location=device_obj)
    stats = compute_norm_stats(train_dataset_path)
    model = build_actor(mode, stats, action_limit=ckpt["config"].get("action_limit", 2.0))
    state = ckpt["model_state"]
    if mode != "mlp_student" and "mask" not in state:
        raise RuntimeError(f"Checkpoint {ckpt_path} does not contain registered mask buffer")
    model.load_state_dict(state, strict=True)
    model.to(device_obj)
    model.eval()
    return model, ckpt


def predict_np(model, obs, device_obj, reset_state=True):
    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32, device=device_obj)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        try:
            y = model(x, reset_state=reset_state)
        except TypeError:
            y = model(x)
    return y.detach().cpu().numpy()


def offline_eval(model, test_npz, device_obj):
    data = load_npz_arrays(test_npz)
    preds = []
    batch = 1024
    obs = data["observations"]
    for start in range(0, obs.shape[0], batch):
        preds.append(predict_np(model, obs[start:start + batch], device_obj))
    pred = np.concatenate(preds, axis=0)
    metrics = action_metrics(pred, data["expert_actions"])
    diag = model.diagnostics_summary()
    metrics.update({k: float(v) for k, v in diag.items()})
    metrics["mask_source"] = "checkpoint_buffer" if hasattr(model, "mask") else "not_applicable"
    return metrics


def rollout_eval(model, env_id="Pendulum-v1", seed=0, n_eval_episodes=50,
                 max_episode_steps=200, device="cuda", perturbation=None,
                 gravity_scale=1.0, max_torque_scale=1.0, expert=None):
    device_obj = require_cuda(device)
    rows = []
    diag_rows = []
    for episode in range(n_eval_episodes):
        env = make_env(env_id, seed=seed + episode, max_episode_steps=max_episode_steps,
                       gravity_scale=gravity_scale, max_torque_scale=max_torque_scale)
        obs, _ = env.reset(seed=seed + episode)
        if perturbation:
            perturbation.reset()
        if hasattr(model, "reset_fast_state"):
            model.reset_fast_state(1, device_obj)
        done = False
        ret = 0.0
        length = 0
        actions = []
        expert_actions = []
        pred_actions = []
        while not done:
            actor_obs = perturbation.apply(obs) if perturbation else obs
            action = predict_np(model, actor_obs, device_obj, reset_state=False)[0]
            next_obs, reward, terminated, truncated, _ = env.step(action)
            if expert is not None:
                exp_action, _ = expert.predict(obs, deterministic=True)
                expert_actions.append(np.asarray(exp_action).reshape(1))
                pred_actions.append(action.reshape(1))
            diag = model.diagnostics_summary()
            if diag:
                diag_rows.append(diag)
            actions.append(float(action[0]))
            ret += float(reward)
            length += 1
            done = bool(terminated or truncated)
            obs = next_obs
        env.close()
        rows.append({
            "episode": episode,
            "return": ret,
            "episode_length": length,
            "action_mean": float(np.mean(actions)),
            "action_std": float(np.std(actions)),
            "action_smoothness": smoothness(actions),
        })
    df = pd.DataFrame(rows)
    summary = {
        "return_mean": float(df["return"].mean()),
        "return_std": float(df["return"].std(ddof=0)),
        "episode_length_mean": float(df["episode_length"].mean()),
        "action_mean": float(df["action_mean"].mean()),
        "action_std": float(df["action_std"].mean()),
        "action_smoothness": float(df["action_smoothness"].mean()),
        "failure_rate": float((df["return"] < -1500).mean()),
    }
    if expert is not None and expert_actions:
        summary["action_mse"] = action_metrics(np.asarray(pred_actions), np.asarray(expert_actions))["action_mse"]
    if diag_rows:
        for key in ["W_fast_norm", "fast_current_ratio", "effective_fast_ratio", "branch_imbalance_ratio", "branch_cv"]:
            vals = [d.get(key, 0.0) for d in diag_rows]
            summary[f"{key}_mean"] = float(np.mean(vals))
    return summary, rows, diag_rows


def evaluate_clean(mode, ckpt_path, dataset_dir, save_dir, seed=0, n_eval_episodes=50,
                   device="cuda", env_id="Pendulum-v1", max_episode_steps=200):
    device_obj = require_cuda(device)
    model, ckpt = load_actor(mode, ckpt_path, Path(dataset_dir) / "pendulum_expert_train.npz", device)
    offline = offline_eval(model, Path(dataset_dir) / "pendulum_expert_test.npz", device_obj)
    rollout, episodes, diag_rows = rollout_eval(
        model, env_id=env_id, seed=seed, n_eval_episodes=n_eval_episodes,
        max_episode_steps=max_episode_steps, device=device)
    out = Path(save_dir)
    ensure_dir(out)
    row = {"mode": mode, "seed": seed, **offline, **rollout}
    pd.DataFrame([row]).to_csv(out / "clean_eval.csv", index=False)
    pd.DataFrame(episodes).to_csv(out / "rollout_episodes.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(out / "diagnostics.csv", index=False)
    write_json(out / "config_eval.json", {"mode": mode, "seed": seed, "checkpoint": str(ckpt_path), "mask_source": row["mask_source"]})
    return row
