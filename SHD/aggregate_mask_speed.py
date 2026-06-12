#!/usr/bin/env python3
"""Aggregate random-vs-block mask speed perturbation results."""
import argparse
import csv
import json
import os
from collections import defaultdict
from statistics import mean


MODES = ("fastslow_random_mask", "fastslow_block_mask")


def read_first_csv(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            return row
    return None


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def safe_float(value, default=0.0):
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def write_csv(path, fields, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def load_config(checkpoint_dir):
    path = os.path.join(checkpoint_dir, "config.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def clean_result_path(clean_root, mode, seed):
    return os.path.join(clean_root, f"{mode}_seed{seed}", "clean_result.csv")


def speed_result_path(speed_root, mode, seed, speed_factor):
    cond = f"speed_{speed_factor}"
    return os.path.join(speed_root, "speed", cond, mode, f"seed{seed}", "robustness_result.csv")


def per_sample_path(speed_root, mode, seed, speed_factor):
    cond = f"speed_{speed_factor}"
    return os.path.join(speed_root, "speed", cond, mode, f"seed{seed}", "robustness_per_sample.csv")


def speed_condition_dirs(speed_root):
    root = os.path.join(speed_root, "speed")
    if not os.path.isdir(root):
        return []
    values = []
    for name in os.listdir(root):
        if not name.startswith("speed_"):
            continue
        values.append(name[len("speed_"):])
    return sorted(values, key=safe_float)


def sample_stats(path):
    rows = read_rows(path)
    if not rows:
        return 0.0, 0.0
    ts = [safe_float(r.get("perturbed_T", r.get("original_T", 0))) for r in rows]
    spikes = [safe_float(r.get("perturbed_spike_count", r.get("original_spike_count", 0))) for r in rows]
    return mean(ts) if ts else 0.0, mean(spikes) if spikes else 0.0


def load_clean_rows(clean_root, checkpoint_root, modes, seeds):
    rows = []
    by_mode = {}
    for mode in modes:
        for seed in seeds:
            row = read_first_csv(clean_result_path(clean_root, mode, seed))
            if not row:
                continue
            cfg = load_config(os.path.join(checkpoint_root, mode, f"seed{seed}"))
            out = {
                "mode": mode,
                "seed": seed,
                "clean_acc": row.get("test_acc", ""),
                "clean_loss": row.get("test_loss", ""),
                "mask_type": cfg.get("mask_type", ""),
                "mask_source": row.get("mask_source", ""),
                "mask_md5": row.get("mask_md5", cfg.get("mask_md5", "")),
                "W_fast_norm_mean": row.get("W_fast_norm_mean", ""),
                "fast_current_ratio_mean": row.get("fast_current_ratio_mean", ""),
                "branch_imbalance_ratio_mean": row.get("branch_imbalance_ratio_mean", ""),
                "branch_cv_mean": row.get("branch_cv_mean", ""),
            }
            rows.append(out)
            by_mode[mode] = out
    return rows, by_mode


def load_speed_rows(speed_root, checkpoint_root, modes, seeds, speed_values):
    rows = []
    by_mode_speed = {}
    for mode in modes:
        for seed in seeds:
            cfg = load_config(os.path.join(checkpoint_root, mode, f"seed{seed}"))
            for sf in speed_values:
                row = read_first_csv(speed_result_path(speed_root, mode, seed, sf))
                if not row:
                    continue
                mean_t, mean_spikes = sample_stats(per_sample_path(speed_root, mode, seed, sf))
                out = {
                    "mode": mode,
                    "seed": seed,
                    "speed_factor": row.get("speed_factor", sf),
                    "acc": row.get("test_acc", ""),
                    "clean_acc_reference": row.get("clean_acc_reference", ""),
                    "acc_drop": row.get("acc_drop", ""),
                    "relative_acc_drop": row.get("relative_acc_drop", ""),
                    "mask_type": cfg.get("mask_type", ""),
                    "mask_md5": row.get("mask_md5", cfg.get("mask_md5", "")),
                    "W_fast_norm_mean": row.get("W_fast_norm_mean", ""),
                    "fast_current_ratio_mean": row.get("fast_current_ratio_mean", ""),
                    "branch_imbalance_ratio_mean": row.get("branch_imbalance_ratio_mean", ""),
                    "branch_cv_mean": row.get("branch_cv_mean", ""),
                    "mean_T": f"{mean_t:.3f}",
                    "mean_spike_count": f"{mean_spikes:.3f}",
                }
                rows.append(out)
                by_mode_speed[(mode, safe_float(sf))] = out
    return rows, by_mode_speed


def compare_random_block(by_speed, speed_values):
    rows = []
    for sf in speed_values:
        key = safe_float(sf)
        r = by_speed.get(("fastslow_random_mask", key))
        b = by_speed.get(("fastslow_block_mask", key))
        if not r or not b:
            continue
        r_acc = safe_float(r["acc"])
        b_acc = safe_float(b["acc"])
        r_drop = safe_float(r["acc_drop"])
        b_drop = safe_float(b["acc_drop"])
        if r_acc > b_acc and r_drop <= b_drop:
            interpretation = "random better and more stable"
        elif r_acc > b_acc and r_drop > b_drop:
            interpretation = "random more accurate but less stable"
        else:
            interpretation = "block not worse; inspect branch metrics"
        rows.append({
            "speed_factor": f"{key:g}",
            "random_acc": f"{r_acc:.6f}",
            "block_acc": f"{b_acc:.6f}",
            "random_minus_block": f"{r_acc - b_acc:.6f}",
            "random_drop": f"{r_drop:.6f}",
            "block_drop": f"{b_drop:.6f}",
            "drop_difference": f"{r_drop - b_drop:.6f}",
            "random_branch_imbalance": r.get("branch_imbalance_ratio_mean", ""),
            "block_branch_imbalance": b.get("branch_imbalance_ratio_mean", ""),
            "interpretation": interpretation,
        })
    return rows


def compare_baseline(baseline_root, by_speed, speed_values, seed):
    rows = []
    if not baseline_root or not os.path.isdir(baseline_root):
        return rows
    for sf in speed_values:
        key = safe_float(sf)
        baseline = read_first_csv(speed_result_path(baseline_root, "baseline_slow_only", seed, sf))
        r = by_speed.get(("fastslow_random_mask", key))
        b = by_speed.get(("fastslow_block_mask", key))
        if not baseline or not r or not b:
            continue
        bl_acc = safe_float(baseline.get("test_acc"))
        r_acc = safe_float(r.get("acc"))
        b_acc = safe_float(b.get("acc"))
        candidates = {
            "baseline_slow_only": bl_acc,
            "fastslow_random_mask": r_acc,
            "fastslow_block_mask": b_acc,
        }
        best_mode = max(candidates, key=candidates.get)
        rows.append({
            "speed_factor": f"{key:g}",
            "baseline_acc": f"{bl_acc:.6f}",
            "random_acc": f"{r_acc:.6f}",
            "block_acc": f"{b_acc:.6f}",
            "random_gain_vs_baseline": f"{r_acc - bl_acc:.6f}",
            "block_gain_vs_baseline": f"{b_acc - bl_acc:.6f}",
            "best_mode": best_mode,
        })
    return rows


def corr(xs, ys):
    if len(xs) < 2:
        return 0.0
    mx, my = mean(xs), mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (vx * vy) ** 0.5


def make_report(args, clean_rows, speed_rows, rb_rows, baseline_rows):
    clean_by_mode = {r["mode"]: r for r in clean_rows}
    speed_by_mode = defaultdict(list)
    for row in speed_rows:
        speed_by_mode[row["mode"]].append(row)

    speed_one_warnings = []
    for mode, clean in clean_by_mode.items():
        clean_acc = safe_float(clean["clean_acc"])
        one = [r for r in speed_by_mode[mode] if abs(safe_float(r["speed_factor"]) - 1.0) < 1e-9]
        if one:
            diff = abs(safe_float(one[0]["acc"]) - clean_acc)
            if diff > 0.005:
                level = "ERROR"
            elif diff > 0.002:
                level = "WARNING"
            else:
                level = "OK"
            speed_one_warnings.append((mode, clean_acc, safe_float(one[0]["acc"]), diff, level))

    compression = [r for r in rb_rows if safe_float(r["speed_factor"]) < 1.0]
    stretching = [r for r in rb_rows if safe_float(r["speed_factor"]) > 1.0]
    random_better_compression = sum(1 for r in compression if safe_float(r["random_minus_block"]) > 0)
    random_better_stretch = sum(1 for r in stretching if safe_float(r["random_minus_block"]) > 0)

    xs = [safe_float(r.get("branch_imbalance_ratio_mean")) for r in speed_rows]
    ys = [safe_float(r.get("acc_drop")) for r in speed_rows]
    imb_drop_corr = corr(xs, ys)
    diag_values = []
    for row in clean_rows + speed_rows:
        diag_values.extend([
            safe_float(row.get("W_fast_norm_mean")),
            safe_float(row.get("fast_current_ratio_mean")),
            safe_float(row.get("branch_imbalance_ratio_mean")),
            safe_float(row.get("branch_cv_mean")),
        ])
    diagnostics_available = any(abs(v) > 1e-12 for v in diag_values)

    random_clean = clean_by_mode.get("fastslow_random_mask", {})
    block_clean = clean_by_mode.get("fastslow_block_mask", {})
    random_acc = safe_float(random_clean.get("clean_acc"))
    block_acc = safe_float(block_clean.get("clean_acc"))
    random_imb = safe_float(random_clean.get("branch_imbalance_ratio_mean"))
    block_imb = safe_float(block_clean.get("branch_imbalance_ratio_mean"))

    if random_better_compression >= max(1, len(compression) - 1) and random_acc > block_acc and block_imb > random_imb:
        conclusion = "A. random mask clearly outperforms block mask and supports a branch-balance explanation."
    elif random_better_compression > len(compression) / 2:
        conclusion = "B. random mask is somewhat better under compression, but evidence is not complete."
    elif random_better_compression == 0 and block_acc >= random_acc:
        conclusion = "D. block mask is better or not worse; re-check the mask hypothesis."
    else:
        conclusion = "C. random/block differences are not decisive; branch imbalance is not the sole factor."

    lines = []
    lines.append("# SHD Mask Speed Report")
    lines.append("")
    lines.append("## Purpose")
    lines.append("")
    lines.append("This focused experiment retrains `fastslow_random_mask` and `fastslow_block_mask` with checkpoint-buffer masks, then evaluates only speed perturbation.")
    lines.append("")
    lines.append("## Mask Check")
    lines.append("")
    lines.append("| Mode | Mask Type | Mask Source | Mask MD5 | Clean Acc | Branch Imbalance | Branch CV |")
    lines.append("|------|-----------|-------------|----------|:---------:|:----------------:|:---------:|")
    for mode in MODES:
        r = clean_by_mode.get(mode, {})
        lines.append(f"| {mode} | {r.get('mask_type','')} | {r.get('mask_source','')} | {r.get('mask_md5','')} | {safe_float(r.get('clean_acc')):.4f} | {safe_float(r.get('branch_imbalance_ratio_mean')):.4f} | {safe_float(r.get('branch_cv_mean')):.4f} |")
    lines.append("")
    lines.append("## Speed=1.00 Sanity")
    lines.append("")
    lines.append("| Mode | Clean Acc | Speed=1.00 Acc | Diff | Status |")
    lines.append("|------|:---------:|:--------------:|:----:|--------|")
    for mode, ca, sa, diff, level in speed_one_warnings:
        lines.append(f"| {mode} | {ca:.4f} | {sa:.4f} | {diff:.4f} | {level} |")
    lines.append("")
    lines.append("## Diagnostic Availability")
    lines.append("")
    if diagnostics_available:
        lines.append("Fast-current and branch diagnostic columns contain nonzero values and can be used as supporting evidence.")
    else:
        lines.append("Fast-current and branch diagnostic columns are all zero or missing in these eval outputs, so branch-balance/fast-current explanations are not interpretable from this run. The accuracy and speed-perturbation curves remain valid.")
    lines.append("")
    lines.append("## Random vs Block Speed Curve")
    lines.append("")
    lines.append("| Speed | Random Acc | Block Acc | Random-Block | Random Drop | Block Drop | Interpretation |")
    lines.append("|:-----:|:----------:|:---------:|:------------:|:-----------:|:----------:|----------------|")
    for r in rb_rows:
        lines.append(f"| {r['speed_factor']} | {safe_float(r['random_acc']):.4f} | {safe_float(r['block_acc']):.4f} | {safe_float(r['random_minus_block']):+.4f} | {safe_float(r['random_drop']):.4f} | {safe_float(r['block_drop']):.4f} | {r['interpretation']} |")
    lines.append("")
    if baseline_rows:
        lines.append("## Baseline Comparison")
        lines.append("")
        lines.append("| Speed | Baseline | Random | Block | Random Gain | Block Gain | Best |")
        lines.append("|:-----:|:--------:|:------:|:-----:|:-----------:|:----------:|------|")
        for r in baseline_rows:
            lines.append(f"| {r['speed_factor']} | {safe_float(r['baseline_acc']):.4f} | {safe_float(r['random_acc']):.4f} | {safe_float(r['block_acc']):.4f} | {safe_float(r['random_gain_vs_baseline']):+.4f} | {safe_float(r['block_gain_vs_baseline']):+.4f} | {r['best_mode']} |")
        lines.append("")
    lines.append("## Focus Questions")
    lines.append("")
    lines.append(f"1. Random clean acc higher than block: {'yes' if random_acc > block_acc else 'no'} ({random_acc:.4f} vs {block_acc:.4f}).")
    lines.append(f"2. Under speed_factor < 1.0, random is higher in {random_better_compression}/{len(compression)} conditions.")
    lines.append(f"3. Under speed_factor > 1.0, random is higher in {random_better_stretch}/{len(stretching)} conditions; inspect drops in the table above.")
    if diagnostics_available:
        lines.append(f"4. Block branch imbalance higher than random at clean: {'yes' if block_imb > random_imb else 'no'} ({block_imb:.4f} vs {random_imb:.4f}).")
        lines.append(f"5. Correlation between branch imbalance and accuracy drop across speed rows: {imb_drop_corr:.4f}.")
        lines.append("6. Fast current ratio stability should be read from `mask_speed_curve.csv`; lower variation across speed factors indicates more stable fast contribution.")
    else:
        lines.append("4. Block branch imbalance higher than random at clean: unavailable; diagnostic columns are all zero/missing.")
        lines.append("5. Correlation between branch imbalance and accuracy drop: unavailable; diagnostic columns are all zero/missing.")
        lines.append("6. Fast current ratio stability: unavailable; diagnostic columns are all zero/missing.")
    lines.append("7. Speed 0.70/0.85 compression advantage is summarized in both random-vs-block and optional baseline tables.")
    lines.append("8. Whether block weakens the compression advantage depends on negative random-minus-block or worse baseline gains at compressed speeds.")
    lines.append("9. Optional baseline comparison is included when baseline speed eval is present.")
    lines.append(f"10. Final selection: {conclusion}")
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append(conclusion)
    lines.append("")
    lines.append("Generated by `aggregate_mask_speed.py`.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_root", default="results_shd/mask_speed_v1/clean_eval")
    parser.add_argument("--speed_root", default="results_shd/mask_speed_v1/speed_eval")
    parser.add_argument("--checkpoint_root", default="results_shd/mask_speed_v1/train")
    parser.add_argument("--baseline_speed_root", default="results_shd/mask_speed_v1/speed_eval_baseline")
    parser.add_argument("--out_dir", default="results_shd/mask_speed_v1_summary")
    parser.add_argument("--modes", nargs="+", default=list(MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    speed_values = speed_condition_dirs(args.speed_root)
    clean_rows, _ = load_clean_rows(args.clean_root, args.checkpoint_root, args.modes, args.seeds)
    speed_rows, by_speed = load_speed_rows(args.speed_root, args.checkpoint_root, args.modes, args.seeds, speed_values)
    rb_rows = compare_random_block(by_speed, speed_values)
    baseline_rows = compare_baseline(args.baseline_speed_root, by_speed, speed_values, args.seeds[0])

    write_csv(os.path.join(args.out_dir, "mask_speed_clean_summary.csv"),
              ["mode", "seed", "clean_acc", "clean_loss", "mask_type", "mask_source",
               "mask_md5", "W_fast_norm_mean", "fast_current_ratio_mean",
               "branch_imbalance_ratio_mean", "branch_cv_mean"], clean_rows)
    write_csv(os.path.join(args.out_dir, "mask_speed_curve.csv"),
              ["mode", "seed", "speed_factor", "acc", "clean_acc_reference", "acc_drop",
               "relative_acc_drop", "mask_type", "mask_md5", "W_fast_norm_mean",
               "fast_current_ratio_mean", "branch_imbalance_ratio_mean", "branch_cv_mean",
               "mean_T", "mean_spike_count"], speed_rows)
    write_csv(os.path.join(args.out_dir, "random_vs_block_speed_comparison.csv"),
              ["speed_factor", "random_acc", "block_acc", "random_minus_block",
               "random_drop", "block_drop", "drop_difference", "random_branch_imbalance",
               "block_branch_imbalance", "interpretation"], rb_rows)
    if baseline_rows:
        write_csv(os.path.join(args.out_dir, "baseline_vs_random_block_speed.csv"),
                  ["speed_factor", "baseline_acc", "random_acc", "block_acc",
                   "random_gain_vs_baseline", "block_gain_vs_baseline", "best_mode"],
                  baseline_rows)

    report = make_report(args, clean_rows, speed_rows, rb_rows, baseline_rows)
    with open(os.path.join(args.out_dir, "MASK_SPEED_REPORT.md"), "w") as f:
        f.write(report)

    print(f"Wrote {args.out_dir}")
    print(f"  clean rows: {len(clean_rows)}")
    print(f"  speed rows: {len(speed_rows)}")
    print(f"  random/block rows: {len(rb_rows)}")
    print(f"  baseline rows: {len(baseline_rows)}")


if __name__ == "__main__":
    main()
