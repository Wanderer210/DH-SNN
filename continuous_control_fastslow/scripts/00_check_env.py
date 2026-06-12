#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from continuous_control_fastslow.src.envs import make_env
from continuous_control_fastslow.src.expert_policy import sb3_available
from continuous_control_fastslow.src.utils import require_cuda


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--env_id", default="Pendulum-v1")
    args = parser.parse_args()
    require_cuda(args.device)
    env = make_env(args.env_id, seed=0)
    obs, _ = env.reset(seed=0)
    env.close()
    print(f"cuda_ok=1")
    print(f"env_ok=1 obs_shape={obs.shape}")
    print(f"stable_baselines3_available={int(sb3_available())}")


if __name__ == "__main__":
    main()
