#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from continuous_control_fastslow.src.collect_expert_data import collect_datasets
from continuous_control_fastslow.src.utils import require_cuda


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--expert_path", default=str(ROOT / "results/expert/ppo_pendulum_seed0.zip"))
    p.add_argument("--save_dir", default=str(ROOT / "results/datasets"))
    p.add_argument("--env_id", default="Pendulum-v1")
    p.add_argument("--n_episodes_train", type=int, default=500)
    p.add_argument("--n_episodes_val", type=int, default=100)
    p.add_argument("--n_episodes_test", type=int, default=100)
    p.add_argument("--max_episode_steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    require_cuda(args.device)
    stats = collect_datasets(
        args.expert_path, args.save_dir, args.env_id,
        args.n_episodes_train, args.n_episodes_val, args.n_episodes_test,
        args.max_episode_steps, args.seed, args.device)
    print(stats)


if __name__ == "__main__":
    main()
