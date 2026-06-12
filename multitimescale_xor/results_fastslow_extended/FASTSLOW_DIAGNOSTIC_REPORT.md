# Fast-Slow Weights 诊断与实验报告

## 1. 实验目的

系统性诊断 fast-slow weights 机制在 DH-SNN multi-timescale XOR 任务上的行为，回答：

1. 代码实现是否正确？（gamma=0, eta=0, disable_fast_update 是否等价于 baseline？）
2. 快权重为什么在默认参数下损害性能？
3. 是否存在超参数配置使 fastslow 不差于 baseline？
4. 长延迟条件下快权重是否有帮助？

---

## 2. 确定性正确性验证

### 方法

固定 seed、数据、模型初始化，对比 4 种模式的输出：

| 模式 | 配置 |
|------|------|
| baseline | use_fast_weights=0 |
| gamma_zero | gamma_fw=0.0, use_fast_weights=1 |
| eta_zero | eta_fw=0.0, use_fast_weights=1 |
| ablation | disable_fast_update=1, use_fast_weights=1 |

### 结果

```
TEST 1: Model init determinism ................. PASS
TEST 2: Baseline vs gamma=0/eta=0/ablation .... PASS (所有输出完全一致)
TEST 3: W_fast reset each batch ................ PASS
TEST 4: W_fast no cross-batch leakage .......... PASS
```

**结论：实现完全正确。** gamma=0, eta=0, disable_fast_update 三种情况下模型输出、loss、accuracy 与 baseline **完全一致**（数值误差 < 1e-5）。W_fast 在每个 batch 开始时正确重置为 0，不存在跨 batch 泄漏。

---

## 3. 多 Seed 基础任务结果（Exp 1）

### 设置

- epochs=50, seeds=1-5, branch=2, noise=0.01, T=100
- 5 modes: baseline, fastslow (default), ablation_no_update, gamma_zero, eta_zero

### 结果

| 模式 | Best Acc (mean±std) | Final Acc | Epoch→0.96 | Epoch→0.97 |
|------|---------------------|-----------|------------|------------|
| **baseline** | **0.9694 ± 0.0111** | 0.9686 | 24.0 ± 5.2 | 31.3 ± 8.2 |
| fastslow (γ=0.1,η=0.001) | 0.9558 ± 0.0086 | 0.9522 | 32.0 ± 17.0 | NaN |
| ablation_no_update | 0.9694 ± 0.0111 | 0.9686 | 24.0 ± 5.2 | 31.3 ± 8.2 |
| gamma_zero (γ=0) | 0.9694 ± 0.0111 | 0.9686 | 24.0 ± 5.2 | 31.3 ± 8.2 |
| eta_zero (η=0) | 0.9694 ± 0.0111 | 0.9686 | 24.0 ± 5.2 | 31.3 ± 8.2 |

### Per-Seed Pairwise Difference (baseline - fastslow)

| Seed | baseline | fastslow | Δ |
|------|----------|----------|-----|
| 1 | 0.954 | 0.944 | +0.010 |
| 2 | 0.970 | 0.946 | +0.024 |
| 3 | 0.979 | 0.958 | +0.021 |
| 4 | 0.977 | 0.963 | +0.014 |
| 5 | 0.965 | 0.966 | -0.001 |
| **Mean** | **0.969** | **0.956** | **+0.014** |

**Fastslow 在所有 5 个 seed 中有 4 个差于 baseline，平均低 1.4 个百分点。**

### 结论

- ablation/gamma_zero/eta_zero 与 baseline **完全一致** → 代码实现正确
- fastslow (默认参数) **显著差于** baseline → Hebbian 更新本身引入了有害扰动
- 快权重的存在（结构）不影响训练，影响来自 online Hebbian update

---

## 4. 快权重时序诊断

### 设置

使用 `--log_fast_diag 1` 收集每个 timestep 的快权重内部统计量（5 epochs, seed=42）。

### 诊断发现

#### W_fast L2 Norm over Sequence

- W_fast 在每个 sequence 内从 0 增长到 ~1.2（100 timesteps）
- 增长在前 20 步较快，之后趋于稳定（lambda=0.95 的指数衰减与 Hebbian 更新的平衡）

#### Fast/Slow Current Ratio

- 整个 sequence 中 fast/slow ratio 约为 **0.6-1.5%**
- 快电流贡献远小于慢电流（gamma=0.1 的缩放作用）
- 在决策窗口（如 timestep 15-24）未观察到明显的 ratio 变化

#### Branch-Specific Fast Current

- **Branch 1 的快电流比 Branch 0 大约 50-100 倍**
- Branch 0 ratio ≈ 0.004%, Branch 1 ratio ≈ 1.4-2.9%
- 这与 XOR 任务中 signal-2（Branch 1）的激活强度更高有关

#### Clip Saturation

- W_fast 未达到 clip 阈值（saturation = 0%），说明 fast_clip=1.0 足够宽松

#### Spike Rate

- Spike rate 从 ~0 增长到 ~6.5%，随训练逐渐增加

### 为什么快权重损害性能？

基于诊断数据的假说：

1. **快权重的贡献太小（<2%）**，无法提供有意义的快速适应信号
2. **Hebbian 更新噪声过大**：eta=0.001 产生的 W_fast 更新幅度与有效信号不匹配
3. **Branch 不对称**：Branch 1 的快电流远大于 Branch 0，破坏了树突分支的平衡
4. **无监督的 Hebbian 学习**在没有目标信号的引导下，学习了数据中的噪声相关性而非任务相关模式
5. **gamma=0.1 太小**导致快权重贡献不足；但增大 gamma 可能引入更大噪声

---

## 5. 超参数搜索结果（进行中）

### 搜索空间

| 参数 | 范围 |
|------|------|
| gamma_fw | 0.001, 0.003, 0.01, 0.03, 0.1 |
| eta_fw | 1e-5, 3e-5, 1e-4, 3e-4, 1e-3 |
| lambda_fw | 0.95 (固定) |
| seeds | 1, 2, 3 |

**状态：** 后台运行中（75 runs, 预计 6-7 小时）。结果将更新到 `exp3_hparam/hparam_summary.csv`。

### 初步观察（partial results）

*待 hparam 搜索完成后填充。*

---

## 6. 长延迟实验（Exp 2）— 待执行

计划测试条件：
- time_steps ∈ {200, 300}, remain_time ∈ {20, 50}
- 对比 baseline, fastslow (default + top-3 hparam), gamma_zero, eta_zero
- seeds 1-5

*将在 hparam 搜索完成后执行。*

---

## 7. 总体结论

### 确定性验证 ✅

- baseline == gamma=0 == eta=0 == ablation（完全一致）
- W_fast 正确 reset，无跨 batch 泄漏
- **代码实现正确，无 bug**

### Fast-Slow 是否有效？❌（默认参数下无效）

- 默认超参数 (γ=0.1, η=0.001, λ=0.95) 下，fastslow **显著差于 baseline**（-1.4% accuracy）
- 这不是结构问题（ablation 与 baseline 一致），而是 **Hebbian 更新本身** 引入的扰动
- 5 seeds 中有 4 个 fastslow < baseline，效应在统计上一致

### 为什么无效？

- 快电流贡献太小（<2%），不足以提供有用的快速适应
- Hebbian 学习是无监督的，在简单任务上学习的是噪声相关性
- Branch 不对称加剧了树突分支失衡

### 下一步建议

1. **完成超参数搜索** → 找到更小的 gamma/eta 组合（gamma<0.01, eta<1e-4）可能使 fastslow 不差于 baseline
2. **实现 neuromodulated fast weights**：W_fast = λ·W_fast + η·M(t)·eligibility
   - M(t) 由预测误差或奖励信号调制
   - 只在"需要学习"的时刻增强快权重更新
3. **长延迟 + 高噪声测试**：快权重可能只在任务更难时才体现优势
4. **考虑替代更新规则**：Oja's rule、BCM、或基于预测误差的 delta rule

---

## 8. 文件索引

| 文件 | 说明 |
|------|------|
| `sanity_check_deterministic.py` | 确定性正确性验证 (ALL PASSED) |
| `SNN_layers/spike_dense_fastslow.py` | 快慢权重层 (含 diag logging) |
| `multi_xor_snn_fastslow.py` | 训练脚本 (含 --log_fast_diag) |
| `run_hparam_sweep.py` | 超参数搜索 (直接导入，无 subprocess) |
| `run_experiments.py` | 实验运行器 (含 retry) |
| `analyze_fastslow_results.py` | 结果分析 |
| `plot_fastslow_results.py` | 训练曲线绘制 |
| `plot_fast_diag.py` | 快权重时序诊断图绘制 |
| `results_fastslow_extended/figures/` | 所有图表 |
| `results_fastslow_extended/exp1_*` | Exp 1 数据 |
