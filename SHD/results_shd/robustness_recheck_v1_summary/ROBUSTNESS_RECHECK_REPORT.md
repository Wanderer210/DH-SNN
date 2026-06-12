# SHD Robustness Recheck Report

**Date**: 2026-06-11 09:58
**Checkpoints**: clean_recheck_v1/train (mask=checkpoint_buffer)
**Test set**: full 2264 samples | **Device**: cuda eval | **Seed**: 0

## 1. Clean Accuracy
| baseline | fastslow | Gain |
|:---:|:---:|:---:|
| 0.8622 | 0.8803 | +0.0181 |

## 2. Noise Robustness
| Mode | Type | Level | Acc | Drop |
|------|------|-------|:---:|:----:|
| baseline_slow_only | channel_dropout | 0.05 | 0.834806 | 0.027385 |
| baseline_slow_only | channel_dropout | 0.1 | 0.794611 | 0.067580 |
| baseline_slow_only | channel_dropout | 0.2 | 0.697880 | 0.164311 |
| baseline_slow_only | channel_dropout | 0.3 | 0.560954 | 0.301237 |
| baseline_slow_only | drop | 0.05 | 0.854240 | 0.007951 |
| baseline_slow_only | drop | 0.1 | 0.816696 | 0.045495 |
| baseline_slow_only | drop | 0.2 | 0.715106 | 0.147085 |
| baseline_slow_only | drop | 0.3 | 0.574647 | 0.287544 |
| baseline_slow_only | insert_by_count | 0.1 | 0.709364 | 0.152827 |
| baseline_slow_only | insert_by_count | 0.2 | 0.443905 | 0.418286 |
| baseline_slow_only | insert_by_count | 0.5 | 0.178445 | 0.683746 |
| baseline_slow_only | insert_by_count | 1.0 | 0.064929 | 0.797262 |
| baseline_slow_only | jitter | 1 | 0.861749 | 0.000442 |
| baseline_slow_only | jitter | 2 | 0.860866 | 0.001325 |
| baseline_slow_only | jitter | 5 | 0.847173 | 0.015018 |
| baseline_slow_only | jitter | 10 | 0.838339 | 0.023852 |
| baseline_slow_only | mixed | mixed | 0.696996 | 0.165195 |
| fastslow_default | channel_dropout | 0.05 | 0.842756 | 0.037544 |
| fastslow_default | channel_dropout | 0.1 | 0.780035 | 0.100265 |
| fastslow_default | channel_dropout | 0.2 | 0.641343 | 0.238957 |
| fastslow_default | channel_dropout | 0.3 | 0.475707 | 0.404593 |
| fastslow_default | drop | 0.05 | 0.849823 | 0.030477 |
| fastslow_default | drop | 0.1 | 0.800795 | 0.079505 |
| fastslow_default | drop | 0.2 | 0.657244 | 0.223056 |
| fastslow_default | drop | 0.3 | 0.484982 | 0.395318 |
| fastslow_default | insert_by_count | 0.1 | 0.663869 | 0.216431 |
| fastslow_default | insert_by_count | 0.2 | 0.419611 | 0.460689 |
| fastslow_default | insert_by_count | 0.5 | 0.202739 | 0.677561 |
| fastslow_default | insert_by_count | 1.0 | 0.089223 | 0.791077 |
| fastslow_default | jitter | 1 | 0.881625 | -0.001325 |
| fastslow_default | jitter | 2 | 0.867049 | 0.013251 |
| fastslow_default | jitter | 5 | 0.839664 | 0.040636 |
| fastslow_default | jitter | 10 | 0.819788 | 0.060512 |
| fastslow_default | mixed | mixed | 0.663869 | 0.216431 |

## 3. Speed Robustness
| Mode | Factor | Acc | Drop |
|------|:------:|:---:|:----:|
| baseline_slow_only | 0.7 | 0.561837 | 0.300354 |
| baseline_slow_only | 0.85 | 0.799028 | 0.063163 |
| baseline_slow_only | 1.0 | 0.862191 | 0.000000 |
| baseline_slow_only | 1.15 | 0.779152 | 0.083039 |
| baseline_slow_only | 1.3 | 0.659894 | 0.202297 |
| fastslow_default | 0.7 | 0.627208 | 0.253092 |
| fastslow_default | 0.85 | 0.855565 | 0.024735 |
| fastslow_default | 1.0 | 0.880300 | -0.000000 |
| fastslow_default | 1.15 | 0.756184 | 0.124116 |
| fastslow_default | 1.3 | 0.587898 | 0.292402 |

## 4. Pairwise Comparison
| Condition | BL Acc | FS Acc | Gain | BL Drop | FS Drop | ΔDrop | Verdict |
|-----------|:------:|:------:|:----:|:-------:|:-------:|:-----:|---------|
| clean | 0.8622 | 0.8803 | +0.0181 | 0.0000 | 0.0000 | +0.0000 | ✅ more accurate & robust |
| channel_dropout_0.05 | 0.8348 | 0.8428 | +0.0079 | 0.0274 | 0.0375 | +0.0102 | ⚠️ more accurate, less robust |
| channel_dropout_0.1 | 0.7946 | 0.7800 | -0.0146 | 0.0676 | 0.1003 | +0.0327 | ❌ worse |
| channel_dropout_0.2 | 0.6979 | 0.6413 | -0.0565 | 0.1643 | 0.2390 | +0.0746 | ❌ worse |
| channel_dropout_0.3 | 0.5610 | 0.4757 | -0.0852 | 0.3012 | 0.4046 | +0.1034 | ❌ worse |
| drop_0.05 | 0.8542 | 0.8498 | -0.0044 | 0.0080 | 0.0305 | +0.0225 | ❌ worse |
| drop_0.1 | 0.8167 | 0.8008 | -0.0159 | 0.0455 | 0.0795 | +0.0340 | ❌ worse |
| drop_0.2 | 0.7151 | 0.6572 | -0.0579 | 0.1471 | 0.2231 | +0.0760 | ❌ worse |
| drop_0.3 | 0.5746 | 0.4850 | -0.0897 | 0.2875 | 0.3953 | +0.1078 | ❌ worse |
| insert_by_count_0.1 | 0.7094 | 0.6639 | -0.0455 | 0.1528 | 0.2164 | +0.0636 | ❌ worse |
| insert_by_count_0.2 | 0.4439 | 0.4196 | -0.0243 | 0.4183 | 0.4607 | +0.0424 | ❌ worse |
| insert_by_count_0.5 | 0.1784 | 0.2027 | +0.0243 | 0.6837 | 0.6776 | -0.0062 | ✅ more accurate & robust |
| insert_by_count_1.0 | 0.0649 | 0.0892 | +0.0243 | 0.7973 | 0.7911 | -0.0062 | ✅ more accurate & robust |
| jitter_1 | 0.8617 | 0.8816 | +0.0199 | 0.0004 | -0.0013 | -0.0018 | ✅ more accurate & robust |
| jitter_10 | 0.8383 | 0.8198 | -0.0186 | 0.0239 | 0.0605 | +0.0367 | ❌ worse |
| jitter_2 | 0.8609 | 0.8670 | +0.0062 | 0.0013 | 0.0133 | +0.0119 | ⚠️ more accurate, less robust |
| jitter_5 | 0.8472 | 0.8397 | -0.0075 | 0.0150 | 0.0406 | +0.0256 | ❌ worse |
| mixed_mixed | 0.6970 | 0.6639 | -0.0331 | 0.1652 | 0.2164 | +0.0512 | ❌ worse |
| speed_0.7 | 0.5618 | 0.6272 | +0.0654 | 0.3004 | 0.2531 | -0.0473 | ✅ more accurate & robust |
| speed_0.85 | 0.7990 | 0.8556 | +0.0565 | 0.0632 | 0.0247 | -0.0384 | ✅ more accurate & robust |
| speed_1.15 | 0.7792 | 0.7562 | -0.0230 | 0.0830 | 0.1241 | +0.0411 | ❌ worse |
| speed_1.3 | 0.6599 | 0.5879 | -0.0720 | 0.2023 | 0.2924 | +0.0901 | ❌ worse |

## 5. Conclusion

**Conclusion B**: Fastslow has clean gain (+0.0181) but robustness gain NOT proven.
Fastslow drops more in 16/22 perturbation conditions.

---
*Generated by run_robustness_only.sh*

在统一 checkpoint-buffer mask、固定 full test set 和统一评估协议下，Fast-Slow Weights 在 clean SHD 上取得 88.03% accuracy，相比 slow-only baseline 的 86.22% 提升 1.81 个百分点。然而，在 spike drop、channel dropout、mixed noise 以及较大 jitter 条件下，fastslow 通常比 baseline 掉点更多，说明当前简单 trace-based Hebbian fast weight 尚未带来整体噪声鲁棒性提升。值得注意的是，在语速压缩条件下，fastslow 表现出明显优势：speed factor 0.70 和 0.85 下分别比 baseline 高 6.54 和 5.65 个百分点；但在语速拉伸条件下则明显弱于 baseline。该结果表明，当前 fastslow 机制更适合捕获短时 spike 共现和时间压缩下的局部动态，而不是通用鲁棒性机制。后续需要引入门控快权重、多时间常数快权重或神经调制因子，以避免噪声统计被无选择地写入 W_fast。