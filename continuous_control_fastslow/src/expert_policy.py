from pathlib import Path

import numpy as np


class AnalyticPDController:
    def __init__(self, kp=-2.0, kd=-0.6, action_limit=2.0):
        self.kp = kp
        self.kd = kd
        self.action_limit = action_limit
        self.source = "analytic_pd_fallback"

    def predict(self, obs, deterministic=True):
        obs_arr = np.asarray(obs, dtype=np.float32)
        single = obs_arr.ndim == 1
        if single:
            obs_arr = obs_arr[None, :]
        theta = np.arctan2(obs_arr[:, 1], obs_arr[:, 0])
        theta_dot = obs_arr[:, 2]
        action = self.kp * theta + self.kd * theta_dot
        action = np.clip(action, -self.action_limit, self.action_limit).astype(np.float32)
        action = action.reshape(-1, 1)
        return (action[0] if single else action), None


def sb3_available():
    try:
        import stable_baselines3  # noqa: F401
        return True
    except Exception:
        return False


def train_ppo_expert(env, save_path, timesteps=100000, seed=0, device="cuda"):
    from stable_baselines3 import PPO

    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        seed=seed,
        device=device,
        n_steps=1024,
        batch_size=256,
        learning_rate=3e-4,
        gamma=0.98,
    )
    model.learn(total_timesteps=timesteps)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    return model


def load_expert(path, device="cuda", action_limit=2.0):
    path = Path(path)
    if path.exists() and sb3_available():
        from stable_baselines3 import PPO
        return PPO.load(str(path), device=device), "sb3_ppo"
    return AnalyticPDController(action_limit=action_limit), "analytic_pd_fallback"


def eval_policy(env, policy, n_episodes=20):
    rows = []
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=episode)
        done = False
        ret = 0.0
        length = 0
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ret += float(reward)
            length += 1
        rows.append({
            "seed": 0,
            "episode": episode,
            "return": ret,
            "episode_length": length,
        })
    return rows
