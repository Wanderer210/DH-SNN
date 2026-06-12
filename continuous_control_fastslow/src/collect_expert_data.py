import json
from pathlib import Path

import numpy as np

from .envs import make_env
from .expert_policy import load_expert
from .utils import ensure_dir, write_json


def collect_split(env_id, expert, n_episodes, max_episode_steps, seed):
    env = make_env(env_id, seed=seed, max_episode_steps=max_episode_steps)
    episode_ids, ts = [], []
    observations, actions, rewards = [], [], []
    dones, terminateds, truncateds, next_observations = [], [], [], []
    returns = []
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        ret = 0.0
        for t in range(max_episode_steps):
            action, _ = expert.predict(obs, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(1)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            episode_ids.append(episode)
            ts.append(t)
            observations.append(obs.astype(np.float32))
            actions.append(action.astype(np.float32))
            rewards.append(float(reward))
            dones.append(done)
            terminateds.append(bool(terminated))
            truncateds.append(bool(truncated))
            next_observations.append(next_obs.astype(np.float32))
            ret += float(reward)
            obs = next_obs
            if done:
                break
        returns.append(ret)
    env.close()
    return {
        "episode_ids": np.asarray(episode_ids, dtype=np.int32),
        "t": np.asarray(ts, dtype=np.int32),
        "observations": np.asarray(observations, dtype=np.float32),
        "expert_actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "done": np.asarray(dones, dtype=np.bool_),
        "terminated": np.asarray(terminateds, dtype=np.bool_),
        "truncated": np.asarray(truncateds, dtype=np.bool_),
        "next_observations": np.asarray(next_observations, dtype=np.float32),
        "returns": np.asarray(returns, dtype=np.float32),
    }


def save_dataset(save_path, data):
    ensure_dir(Path(save_path).parent)
    np.savez_compressed(save_path, **data)


def stats_for_split(data, n_episodes):
    obs = data["observations"]
    actions = data["expert_actions"]
    returns = data["returns"]
    return {
        "observation_mean": obs.mean(axis=0).tolist(),
        "observation_std": (obs.std(axis=0) + 1e-6).tolist(),
        "action_mean": actions.mean(axis=0).tolist(),
        "action_std": (actions.std(axis=0) + 1e-6).tolist(),
        "n_episodes": int(n_episodes),
        "n_steps": int(obs.shape[0]),
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std()),
        "action_min": actions.min(axis=0).tolist(),
        "action_max": actions.max(axis=0).tolist(),
    }


def collect_datasets(expert_path, save_dir, env_id="Pendulum-v1",
                     n_episodes_train=500, n_episodes_val=100, n_episodes_test=100,
                     max_episode_steps=200, seed=0, device="cuda"):
    expert, expert_source = load_expert(expert_path, device=device)
    save_dir = Path(save_dir)
    specs = {
        "train": n_episodes_train,
        "val": n_episodes_val,
        "test": n_episodes_test,
    }
    stats = {"expert_source": expert_source, "splits": {}}
    for offset, (split, n_episodes) in enumerate(specs.items()):
        data = collect_split(env_id, expert, n_episodes, max_episode_steps, seed + 1000 * offset)
        save_dataset(save_dir / f"pendulum_expert_{split}.npz", data)
        stats["splits"][split] = stats_for_split(data, n_episodes)
    write_json(save_dir / "dataset_stats.json", stats)
    return stats
