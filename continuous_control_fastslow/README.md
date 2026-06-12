# Continuous Control Fast-Slow SNN

Stage 1 experiments for Pendulum-v1 expert imitation learning.

This folder is self-contained and does not modify the existing SHD experiments.
The first stage trains or loads a Pendulum expert, collects expert trajectories,
trains supervised student actors, evaluates clean rollouts, and runs simple
robustness checks.

## Install

If the current environment is missing dependencies, install:

```bash
pip install gymnasium[classic-control] stable-baselines3 pandas numpy matplotlib pyyaml tqdm
```

## Smoke Test

```bash
bash continuous_control_fastslow/scripts/run_stage1_pendulum.sh --smoke 1
```

Smoke outputs are written under `continuous_control_fastslow/results_smoke/`.

## Formal Stage 1

```bash
bash continuous_control_fastslow/scripts/run_stage1_pendulum.sh
```

Formal outputs are written under `continuous_control_fastslow/results/`.

All training and evaluation scripts default to `--device cuda`. If CUDA is not
available or errors, the scripts fail instead of silently falling back to CPU.
