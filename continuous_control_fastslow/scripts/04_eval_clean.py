#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from continuous_control_fastslow.src.evaluate_actor import evaluate_clean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", default=str(ROOT / "results/datasets"))
    p.add_argument("--student_root", default=str(ROOT / "results/students"))
    p.add_argument("--save_root", default=str(ROOT / "results/eval/clean"))
    p.add_argument("--modes", nargs="+", default=[
        "mlp_student", "snn_slow_only", "snn_fastslow_random_mask",
        "gamma_zero_control", "eta_zero_control"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_eval_episodes", type=int, default=50)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    rows = []
    for mode in args.modes:
        ckpt = Path(args.student_root) / mode / f"seed{args.seed}" / "model_best.pth"
        out = Path(args.save_root) / mode / f"seed{args.seed}"
        rows.append(evaluate_clean(mode, ckpt, args.dataset_dir, out, args.seed,
                                   args.n_eval_episodes, args.device))
    print(rows)


if __name__ == "__main__":
    main()
