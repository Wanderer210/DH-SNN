# SHD Fast-Slow Experiment Report
## Experiment Setup
- Save root: `results_shd/formal_gpu_v1`
- Modes: 6
- Total runs: 6

## Results by Mode

| Mode | Seeds | Best Acc (mean±std) | Final Acc | Fast Curr Ratio | Branch Imbalance |
|------|-------|---------------------|-----------|-----------------|------------------|
| baseline_slow_only | 1 | 0.8660±0.0000 | 0.8260 | 0.0000 | 0.0000 |
| eta_zero_control | 1 | 0.8660±0.0000 | 0.8260 | 0.0000 | 0.0000 |
| fastslow_block_mask | 1 | 0.8620±0.0000 | 0.8560 | 0.0052 | 380.6109 |
| fastslow_default | 1 | 0.8920±0.0000 | 0.8460 | 0.0048 | 3.7707 |
| fastslow_random_mask | 1 | 0.8920±0.0000 | 0.8460 | 0.0048 | 3.7707 |
| gamma_zero_control | 1 | 0.8660±0.0000 | 0.8260 | 0.0046 | 0.0000 |

## Pairwise Comparisons

| Comparison | Δ Best Acc | Interpretation |
|------------|-----------|----------------|
| fastslow vs baseline | +0.0260 | fastslow > baseline |
| gamma=0 vs baseline | +0.0000 | no significant difference |
| eta=0 vs baseline | +0.0000 | no significant difference |
| block vs random mask | -0.0300 | fastslow < baseline |

## Failed Runs

No failed runs.
