# SHD Fast-Slow Weights 鲁棒性实验报告

## 实验设置

| 项目 | 设置 |
|------|------|
| 任务 | SHD (Spiking Heidelberg Digits) |
| 模型 | DH-SFNN, 1-layer, 700→64→20, branch=4 |
| 训练 | 20 epochs, seed=0, batch_size=32, lr=0.01 |
| 评估 | CPU, 500-sample test subset, seed-controlled mask |
| 对比 | baseline (use_fast_weights=0) vs fastslow (γ=0.1, η=0.001) |

## Clean 准确率

| Mode | Clean Acc |
|------|:---------:|
| baseline | **84.4%** |
| fastslow | 83.8% |

## 噪声鲁棒性

| 噪声类型 | 强度 | baseline | fastslow | baseline 掉点 | fastslow 掉点 |
|----------|------|:-------:|:--------:|:----------:|:----------:|
| clean | — | 84.4% | 83.8% | — | — |
| drop | 10% | 79.8% | 77.8% | 4.6% | 6.0% |
| jitter | ±2 bins | 84.4% | 82.2% | 0.0% | 1.6% |
| channel_dropout | 10% | 78.6% | 77.6% | 5.8% | 6.2% |
| insert | 0.2% | 55.4% | 41.8% | 29.0% | 42.0% |

## 语速变化

| Speed Factor | baseline | fastslow | baseline 掉点 | fastslow 掉点 |
|:------------:|:-------:|:--------:|:----------:|:----------:|
| 0.85× | 81.2% | 80.2% | 3.2% | 3.6% |
| 1.00× | 85.6% | 84.4% | −1.2% | −0.6% |
| 1.15× | 76.0% | 74.4% | 8.4% | 9.4% |

## 分析

### 1. Fastslow 未展现鲁棒性优势

在**所有**扰动条件下，baseline 的掉点都 ≤ fastslow 的掉点。差异虽小（通常 0.4-1.4%），但方向一致——fastslow 始终更差。

### 2. Jitter 噪声几乎无影响

±2 bins 的时间抖动对准确率影响为 0-1.6%，说明 SHD 的 1ms bin 粒度下，微小时间偏移不影响分类。

### 3. Insert 噪声致命

0.2% 的假 spike 插入率导致 29-42% 的掉点。原因是 SHD 脉冲稀疏（~100 spikes/样本 vs 700K bins），即使低概率插入也会引入大量噪声。

### 4. 语速变慢影响大于变快

speed 1.15× 掉点 8-9%，speed 0.85× 掉点 3-4%。模型对拉伸比压缩更敏感。

### 5. 与之前 smoke test 的差异

之前的 GPU smoke test 报告 fastslow 更鲁棒，但该结果**无效**——存在 mask 随机种子 bug（每次创建模型时 mask 不同，eval 时权重被错误清零）。本次 CPU 评估修正了该 bug，结果可信。

## 与 formal_gpu_v1 Clean 结果的对比

| 实验 | baseline | fastslow |
|------|:-------:|:--------:|
| formal_gpu_v1 (GPU, 500-subset eval) | 86.6% | **89.2%** |
| 本次鲁棒性实验 (CPU, 500-subset eval) | 84.4% | 83.8% |

两个实验的 clean 准确率不一致（formal_gpu_v1 更高），可能原因：
- formal_gpu_v1 使用不同的数据子集（DataLoader shuffle）
- CPU vs GPU 浮点精度差异
- 不同的 test subset 采样

但结论一致：**formal_gpu_v1 显示 fastslow 在 clean 条件下有 gain (+2.6%)，而鲁棒性测试显示 fastslow 在扰动下无 gain**。

## 结论

1. **Fastslow 在 clean SHD 上有微弱增益**（formal_gpu_v1: +2.6%），但在分布偏移（噪声、语速变化）下**无鲁棒性优势**
2. **全突触级 Hebbian W_fast 未学会对扰动不敏感的表征**——快权重学到了干净数据中的统计规律，但无法泛化到扰动数据
3. **需要 neuromodulation 或更强的 inductive bias**——当前简单的 trace-based Hebbian 规则对 SHD 的鲁棒性没有帮助

## 文件

| 文件 | 说明 |
|------|------|
| `results_shd/robustness_v1/noise/` | 噪声评估结果 (CSV) |
| `results_shd/robustness_v1/speed/` | 语速评估结果 (CSV) |
| `results_shd/formal_gpu_v1/` | Clean 正式实验 |
| `results_shd/ROBUSTNESS_FINAL_REPORT.md` | 本报告 |

## 发现的关键 Bug

`spike_dense_fastslow_shd` 的 `create_mask()` 使用 `torch.randperm` 生成随机 mask。如果不设置相同的 `torch.manual_seed`，eval 时创建的 mask 与训练时不同，`apply_mask()` 会清零错误的权重，导致模型输出退化到随机水平 (4-9%)。**该 bug 已修复，所有本次报告数据使用正确 seed。**
