#!/usr/bin/env python3
import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from continuous_control_fastslow.src.train_imitation import train_modes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", default=str(ROOT / "results/datasets"))
    p.add_argument("--save_root", default=str(ROOT / "results/students"))
    p.add_argument("--modes", nargs="+", default=[
        "mlp_student", "snn_slow_only", "snn_fastslow_random_mask",
        "gamma_zero_control", "eta_zero_control"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    try:
        outputs = train_modes(
            args.modes, args.dataset_dir, args.save_root,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            weight_decay=args.weight_decay, grad_clip=args.grad_clip,
            seed=args.seed, device=args.device)
        print(outputs)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
