#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from continuous_control_fastslow.src.evaluate_actor import load_actor, rollout_eval
from continuous_control_fastslow.src.expert_policy import load_expert
from continuous_control_fastslow.src.perturbations import ObservationPerturbation
from continuous_control_fastslow.src.utils import ensure_dir, require_cuda, write_json


def condition_specs(smoke=False):
    if smoke:
        return [
            ("noise", 0.05),
            ("delay", 2),
            ("hold", 0.2),
            ("dynamics_gravity", 1.2),
            ("dynamics_torque", 0.8),
        ]
    specs = []
    specs += [("noise", v) for v in [0.01, 0.05, 0.10, 0.20]]
    specs += [("delay", v) for v in [1, 2, 4, 8]]
    specs += [("hold", v) for v in [0.1, 0.2, 0.3, 0.5]]
    specs += [("dynamics_gravity", v) for v in [0.8, 1.0, 1.2]]
    specs += [("dynamics_torque", v) for v in [0.8, 1.0, 1.2]]
    return specs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", default=str(ROOT / "results/datasets"))
    p.add_argument("--student_root", default=str(ROOT / "results/students"))
    p.add_argument("--expert_path", default=str(ROOT / "results/expert/ppo_pendulum_seed0.zip"))
    p.add_argument("--save_root", default=str(ROOT / "results/eval/robustness"))
    p.add_argument("--modes", nargs="+", default=[
        "mlp_student", "snn_slow_only", "snn_fastslow_random_mask",
        "gamma_zero_control", "eta_zero_control"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_eval_episodes", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", type=int, default=0)
    args = p.parse_args()
    require_cuda(args.device)
    expert, expert_source = load_expert(args.expert_path, device=args.device)
    rows = []
    train_npz = Path(args.dataset_dir) / "pendulum_expert_train.npz"
    for condition, value in condition_specs(bool(args.smoke)):
        for mode in args.modes:
            ckpt = Path(args.student_root) / mode / f"seed{args.seed}" / "model_best.pth"
            model, _ = load_actor(mode, ckpt, train_npz, args.device)
            perturbation = None
            gravity_scale = 1.0
            max_torque_scale = 1.0
            if condition in ("noise", "delay", "hold"):
                perturbation = ObservationPerturbation(condition, value, seed=args.seed)
            elif condition == "dynamics_gravity":
                gravity_scale = float(value)
            elif condition == "dynamics_torque":
                max_torque_scale = float(value)
            summary, episodes, diag_rows = rollout_eval(
                model, seed=args.seed, n_eval_episodes=args.n_eval_episodes,
                device=args.device, perturbation=perturbation,
                gravity_scale=gravity_scale, max_torque_scale=max_torque_scale,
                expert=expert)
            out = Path(args.save_root) / f"{condition}_{value}" / mode / f"seed{args.seed}"
            ensure_dir(out)
            row = {"condition": condition, "value": value, "mode": mode, "seed": args.seed, **summary}
            rows.append(row)
            pd.DataFrame([row]).to_csv(out / "robustness_eval.csv", index=False)
            pd.DataFrame(episodes).to_csv(out / "rollout_episodes.csv", index=False)
            pd.DataFrame(diag_rows).to_csv(out / "diagnostics.csv", index=False)
            write_json(out / "config_eval.json", {
                "condition": condition,
                "value": value,
                "mode": mode,
                "seed": args.seed,
                "expert_source": expert_source,
                "dynamics_shift_implemented": condition.startswith("dynamics"),
            })
    print(rows)


if __name__ == "__main__":
    main()
