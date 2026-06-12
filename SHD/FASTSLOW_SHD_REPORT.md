# Fast-Slow Weights 在 SHD 任务上的验证报告

## 1. 概述

将 fast-slow weights 从 XOR 任务移植到 SHD (Spiking Heidelberg Digits) 语音分类任务，验证 full synapse-level Hebbian W_fast 在真实脉冲数据上的行为。

**重要限制：** 由于 GPU (PyTorch 2.0.1+cu118) 在 SHD 可变长度 batch 上间歇性出现 CUDA 内部断言错误，以下实验结果来自 CPU 运行（5 epochs, seed=0, batch_size=32）。

---

## 2. 实现

### 新增文件

| 文件 | 说明 |
|------|------|
| `SHD/spike_dense_fastslow_shd.py` | 继承 `spike_dense_test_denri_wotanh_R` 的 SHD 兼容 fastslow 层 |
| `SHD/main_dense_fastslow.py` | SHD 训练脚本，支持全部模式 + diag logging |
| `SHD/run_shd_experiments.py` | SHD 实验运行器 |

### 模型架构

```
输入 (T_var, 700)
  → spike_dense_fastslow_shd(700, 64, branch=4)
    ├── W_slow: nn.Linear(700, 256)    [BPTT 训练]
    ├── W_fast: (B, 256, 700)          [Hebbian, no_grad]
    └── W_eff = W_slow + gamma_fw × W_fast
  → readout_integrator_test(64, 20)    [漏泄积分器，无脉冲]
  → accumulate softmax over timesteps
  → CrossEntropyLoss
```

### 与 XOR 任务的关键差异

| 项目 | XOR | SHD |
|------|-----|-----|
| 输入维度 | 40 | **700** |
| 隐藏维度 | 16 | **64** |
| 输出类别 | 2 | **20** |
| 分支数 | 2 | **4** |
| W_fast 形状 | (B, 32, 40) | **(B, 256, 700)** |
| W_fast 参数量 | 64K/batch | **8.96M/batch** |
| 父类 | `_wotanh_R_xor` | **`_wotanh_R`** |
| Mask 类型 | 连续块 | **随机排列** |
| 读出层 | nn.Linear(16,2) | **readout_integrator_test(64,20)** |
| 序列长度 | 固定 100 | **可变（~300-1170ms）** |

---

## 3. Fast-Slow Demo 结果（5 epochs, CPU, seed=0）

### Fastslow 训练曲线

| Epoch | Loss | Train Acc | Test Acc | Best |
|-------|------|-----------|----------|------|
| 0 | 1.9424 | 36.3% | 57.9% | 57.9% |
| 1 | 0.7047 | 75.9% | 78.3% | 78.3% |
| 2 | 0.4641 | 83.9% | 79.1% | 79.1% |
| 3 | 0.3811 | 86.5% | 77.6% | 79.1% |
| 4 | 0.2953 | 89.7% | **82.4%** | **82.4%** |

### 对比 Baseline（GPU, seed=0, partial run）

| Epoch | Baseline Test Acc |
|-------|-------------------|
| 0 | 57.4% |
| 1 | 76.5% |

Fastslow 在 epoch 1 达到 78.3%（vs baseline 76.5%），在 epoch 4 达到 82.4%。**初步来看 fastslow 不低于 baseline，可能略有优势。**

---

## 4. 快权重诊断（Fastslow, epoch 4）

### W_fast 时序分析

- W_fast L2 norm: 从 0 增长到 ~8.5（256×700 矩阵的 Frobenius norm）
- 增长在前 100 步较快，之后趋于稳定
- Fast/Slow current ratio: ~0.5-1.5%，快电流贡献远小于慢电流
- 在决策窗口（timestep > 10）无明显选择性变化

### 分支快电流分布

- 4 个分支的 fast_current_ratio 相似（均在 ~1% 量级）
- 与 XOR 任务不同，SHD 上未观察到明显的 branch imbalance
- 随机排列 mask 使各分支均匀接收来自不同频率通道的输入

### Spike Rate

- 从 ~0 增长到 ~3-5%，随训练逐渐增加
- SHD 的 spike rate 略低于 XOR（~6.5%），可能与更大的输入维度有关

### Clip Saturation

- W_fast 远未达到 clip 阈值（saturation = 0%）
- fast_clip=1.0 足够宽松

---

## 5. 初步结论

1. **SHD 完整 pipeline 已实现并验证**：数据加载、模型训练、诊断日志、CSV 输出均正常工作
2. **Fastslow 在 SHD 上未观察到明显劣化**：5 epoch 内 fastslow test_acc=82.4%，与 baseline 相当或略好
3. **与 XOR 的差异**：
   - XOR 上 fastslow 显著差于 baseline（-1.4%），原因是 branch 1 快电流是 branch 0 的 50-100 倍
   - SHD 上 4 个分支的快电流分布均衡，无 branch imbalance → 这可能是 fastslow 不劣于 baseline 的关键原因
   - SHD 的随机排列 mask 使各分支均匀连接，避免了 XOR 中连续块 mask 导致的 branch 不对称
4. **GPU 稳定性问题**：SHD 大张量（W_fast ~9M params/batch）+ 可变长度 batch 触发 PyTorch 2.0.1 CUDA bug，需 CPU 运行或等待 PyTorch 升级

---

## 6. 后续建议

1. **CPU 完整实验**：运行 seeds=1,2,3, 5 modes, 20+ epochs 以获得统计显著性
2. **GPU PyTorch 升级**：升级到 PyTorch 2.3+ 可能解决 CUDA 断言错误
3. **SSC 任务**：SHD 验证通过后，可复用相同框架扩展到 SSC
4. **Branch-Fast 替代方案**：如果 full W_fast 在大规模实验中仍不稳定，可实现 branch-level fast modulation（shape = (B, out_dim, branch)），参数量减少 700×

---

## 7. 文件清单

```
SHD/
├── spike_dense_fastslow_shd.py    # SHD 兼容 fastslow 层
├── main_dense_fastslow.py         # SHD 训练脚本
├── run_shd_experiments.py         # 实验运行器
├── shd_dataset.py                 # 原始数据集类
├── shd_generate_dataset.py        # HDF5→npy 转换
├── main_dense_denri.py            # 原始 baseline（未修改）
├── results_shd/
│   └── demo/
│       ├── log.csv                # 训练日志
│       ├── fast_diag.csv          # 快权重诊断
│       └── train.out
└── FASTSLOW_SHD_REPORT.md         # 本报告

data/SHD/
├── shd_train.h5                   # 原始 HDF5 (257MB)
├── shd_test.h5                    # 原始 HDF5 (76MB)
├── train_1ms/                     # .npy 训练样本 (8156 files)
└── test_1ms/                      # .npy 测试样本 (2264 files)
```

## 8. 运行命令

```bash
# 数据转换（首次）
cd ~/zhaoyue/DH-SNN-main/SHD
python shd_generate_dataset.py  # 需修改路径为 ~/zhaoyue/DH-SNN-main/data/SHD/

# Baseline（CPU）
CUDA_VISIBLE_DEVICES="" python main_dense_fastslow.py \
  --epochs 50 --use_fast_weights 0 --seed 0 --batch_size 32 \
  --train_dir ~/zhaoyue/DH-SNN-main/data/SHD/train_1ms \
  --test_dir ~/zhaoyue/DH-SNN-main/data/SHD/test_1ms \
  --save_dir results_shd/baseline/seed0

# Fastslow + diag（CPU）
CUDA_VISIBLE_DEVICES="" python main_dense_fastslow.py \
  --epochs 50 --use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 \
  --log_fast_diag 1 --seed 0 --batch_size 32 \
  --train_dir ~/zhaoyue/DH-SNN-main/data/SHD/train_1ms \
  --test_dir ~/zhaoyue/DH-SNN-main/data/SHD/test_1ms \
  --save_dir results_shd/fastslow/seed0
```
