#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from continuous_control_fastslow.src.aggregate_results import generate_report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result_root", default=str(ROOT / "results"))
    args = p.parse_args()
    report = generate_report(args.result_root)
    print(f"report={report}")


if __name__ == "__main__":
    main()
