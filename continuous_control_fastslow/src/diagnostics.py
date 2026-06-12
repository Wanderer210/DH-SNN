import numpy as np


FAST_DIAG_FIELDS = [
    "epoch",
    "W_fast_norm",
    "fast_current_norm",
    "fast_current_norm_raw",
    "fast_current_norm_modulated",
    "slow_current_norm",
    "fast_current_ratio",
    "effective_fast_ratio",
    "effective_fast_ratio_before_gate",
    "effective_fast_ratio_after_gate",
    "gate_mean",
    "gate_std",
    "gate_min",
    "gate_max",
    "branch_0_fast_ratio",
    "branch_1_fast_ratio",
    "branch_2_fast_ratio",
    "branch_3_fast_ratio",
    "branch_imbalance_ratio",
    "branch_cv",
    "hidden_activity_rate",
    "action_mean",
    "action_std",
]


def average_diag(diags):
    if not diags:
        return {}
    keys = sorted({k for d in diags for k in d})
    out = {}
    for key in keys:
        vals = [d[key] for d in diags if key in d and np.isfinite(d[key])]
        out[key] = float(np.mean(vals)) if vals else 0.0
    return out
