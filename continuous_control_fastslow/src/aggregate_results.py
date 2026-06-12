from pathlib import Path
import glob

import pandas as pd

from .utils import read_json, write_json


PAIRWISE = [
    ("snn_fastslow_random_mask", "snn_slow_only"),
    ("gamma_zero_control", "snn_slow_only"),
    ("eta_zero_control", "snn_slow_only"),
    ("mlp_student", "snn_slow_only"),
    ("mlp_student", "snn_fastslow_random_mask"),
]


def read_many(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        path = Path(path)
        try:
            df = pd.read_csv(path)
            df["source_file"] = str(path)
            rows.append(df)
        except Exception:
            pass
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def markdown_table(df):
    if df.empty:
        return ""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def pairwise(clean_df, robust_df):
    rows = []
    if clean_df.empty:
        return pd.DataFrame(rows)
    by_mode = clean_df.groupby("mode").mean(numeric_only=True)
    for a, b in PAIRWISE:
        if a in by_mode.index and b in by_mode.index:
            rows.append({
                "comparison": f"{a} vs {b}",
                "clean_action_mse_delta": by_mode.loc[a].get("action_mse", 0.0) - by_mode.loc[b].get("action_mse", 0.0),
                "clean_return_delta": by_mode.loc[a].get("return_mean", 0.0) - by_mode.loc[b].get("return_mean", 0.0),
            })
    if not robust_df.empty:
        r = robust_df.groupby("mode").mean(numeric_only=True)
        for row in rows:
            a, b = row["comparison"].split(" vs ")
            if a in r.index and b in r.index:
                row["robust_return_delta_mean"] = r.loc[a].get("return_mean", 0.0) - r.loc[b].get("return_mean", 0.0)
    return pd.DataFrame(rows)


def generate_report(result_root):
    result_root = Path(result_root)
    report_dir = result_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    clean_df = read_many(str(result_root / "eval/clean/*/seed*/clean_eval.csv"))
    robust_df = read_many(str(result_root / "eval/robustness/*/*/seed*/robustness_eval.csv"))
    imitation_rows = []
    for path in sorted((result_root / "students").glob("*/seed*/log.csv")):
        df = pd.read_csv(path)
        mode = path.parts[-3]
        row = df.iloc[-1].to_dict()
        row["mode"] = mode
        row["source_file"] = str(path)
        imitation_rows.append(row)
    imitation_df = pd.DataFrame(imitation_rows)
    pairs = pairwise(clean_df, robust_df)

    if not clean_df.empty:
        clean_df.to_csv(report_dir / "rollout_metrics.csv", index=False)
        clean_df[["mode", "seed", "action_mse", "action_mae", "action_corr", "action_sign_acc", "action_saturation_rate"]].to_csv(
            report_dir / "imitation_metrics.csv", index=False)
    else:
        pd.DataFrame().to_csv(report_dir / "rollout_metrics.csv", index=False)
        pd.DataFrame().to_csv(report_dir / "imitation_metrics.csv", index=False)
    robust_df.to_csv(report_dir / "robustness_metrics.csv", index=False)
    imitation_df.to_csv(report_dir / "summary_by_mode.csv", index=False)
    pairs.to_csv(report_dir / "pairwise_comparisons.csv", index=False)

    stats = read_json(result_root / "datasets/dataset_stats.json", default={})
    expert_eval = result_root / "expert/expert_eval.csv"
    expert_text = "Expert evaluation was not found."
    if expert_eval.exists():
        edf = pd.read_csv(expert_eval)
        expert_text = f"Expert mean return: {edf['return'].mean():.3f} over {len(edf)} episodes."
    dataset_text = "Dataset statistics were not found."
    if stats and "splits" in stats:
        train = stats["splits"].get("train", {})
        dataset_text = f"Train split: {train.get('n_episodes', 0)} episodes, {train.get('n_steps', 0)} steps, return mean {train.get('return_mean', 0):.3f}."

    clean_summary = "Clean evaluation not available yet."
    if not clean_df.empty:
        cols = ["mode", "action_mse", "return_mean", "fast_current_ratio_mean", "W_fast_norm_mean"]
        available = [c for c in cols if c in clean_df.columns]
        clean_summary = markdown_table(clean_df[available])

    robust_summary = "Robustness evaluation not available yet."
    if not robust_df.empty:
        available = [c for c in ["condition", "value", "mode", "return_mean", "action_smoothness", "fast_current_ratio_mean"] if c in robust_df.columns]
        robust_summary = markdown_table(robust_df[available])

    pair_text = markdown_table(pairs) if not pairs.empty else "Pairwise comparisons not available yet."
    report = f"""# Stage 1 Pendulum-v1 Imitation Report

## Purpose

This stage tests whether the current fast-slow SNN actor can learn a low-dimensional continuous state to continuous action mapping before attempting end-to-end RL. Pendulum-v1 is used because it is small, deterministic enough for fast iteration, and has a continuous torque action.

## Expert Policy Quality

{expert_text}

## Dataset Statistics

{dataset_text}

## Student Imitation and Clean Rollout Results

{clean_summary}

## Robustness Results

{robust_summary}

## Pairwise Comparisons

{pair_text}

## Interpretation

All conclusions from a single seed are preliminary evidence only. Fast-slow is considered better than slow-only only when it improves both held-out action MSE or online return in the relevant condition. Gamma-zero and eta-zero controls help identify whether benefits come from fast current injection or fast-weight updates.

## Next Step

If smoke and formal seed-0 runs are stable, the next controlled step is either LunarLanderContinuous imitation or PPO/SAC fine-tuning from the imitation actor. PPO/SAC SNN training should remain a separate Stage 2 experiment.
"""
    (report_dir / "STAGE1_PENDULUM_REPORT.md").write_text(report, encoding="utf-8")
    return report_dir / "STAGE1_PENDULUM_REPORT.md"
