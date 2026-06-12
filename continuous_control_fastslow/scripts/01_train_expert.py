#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from continuous_control_fastslow.src.envs import make_env
from continuous_control_fastslow.src.expert_policy import (
    AnalyticPDController,
    eval_policy,
    sb3_available,
    train_ppo_expert,
)
from continuous_control_fastslow.src.utils import ensure_dir, require_cuda, set_seed, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save_dir", default=str(ROOT / "results/expert"))
    p.add_argument("--env_id", default="Pendulum-v1")
    p.add_argument("--timesteps", type=int, default=100000)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_episode_steps", type=int, default=200)
    args = p.parse_args()

    require_cuda(args.device)
    set_seed(args.seed)
    save_dir = Path(args.save_dir)
    ensure_dir(save_dir)
    env = make_env(args.env_id, seed=args.seed, max_episode_steps=args.max_episode_steps)
    expert_path = save_dir / f"ppo_pendulum_seed{args.seed}.zip"
    if sb3_available():
        policy = train_ppo_expert(env, expert_path, args.timesteps, args.seed, args.device)
        source = "sb3_ppo"
    else:
        policy = AnalyticPDController()
        source = "analytic_pd_fallback"
        print("WARNING: stable-baselines3 unavailable; using analytic PD fallback expert.")
    env.close()
    eval_env = make_env(args.env_id, seed=args.seed + 99, max_episode_steps=args.max_episode_steps)
    rows = eval_policy(eval_env, policy, n_episodes=args.eval_episodes)
    eval_env.close()
    df = pd.DataFrame(rows)
    df.to_csv(save_dir / "expert_eval.csv", index=False)
    mean_return = float(df["return"].mean())
    write_json(save_dir / "expert_info.json", {
        "source": source,
        "path": str(expert_path) if expert_path.exists() else "",
        "mean_return": mean_return,
        "timesteps": args.timesteps,
        "seed": args.seed,
    })
    if mean_return < -1200:
        print(f"WARNING: expert mean return is low: {mean_return:.3f}")
    print(f"expert_source={source} mean_return={mean_return:.3f}")


if __name__ == "__main__":
    main()
