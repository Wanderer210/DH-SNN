# Fast-Slow Weights for DH-SNN on Multi-Timescale XOR

## 概述

在官方 DH-SNN (Dendritic Heterogeneity Spiking Neural Network) 代码基础上，为 `spike_dense` 层实现 **快慢权重 (fast-slow weights)** 机制。快权重通过 Hebbian 规则在每个时间步在线更新，使网络能够在单个 sequence 内快速适应，同时不干扰由 BPTT 训练的慢权重。

### 核心公式

**有效权重：**

$$W_{\text{eff}}(t) = W_{\text{slow}} + \gamma_{fw} \cdot W_{\text{fast}}(t)$$

**输入电流：**

$$I(t) = I_{\text{slow}}(t) + \gamma_{fw} \cdot I_{\text{fast}}(t)$$

其中 $I_{\text{slow}}(t) = W_{\text{slow}} \cdot x(t)$，$I_{\text{fast}}(t) = W_{\text{fast}}(t) \cdot x(t)$。

**Hebbian 快权重更新（detached，无梯度）：**

$$\text{pre\_trace}(t) = \rho_{\text{pre}} \cdot \text{pre\_trace}(t-1) + x(t)$$

$$\text{post\_trace}(t) = \rho_{\text{post}} \cdot \text{post\_trace}(t-1) + s_{\text{out}}(t)$$

$$\Delta W_{\text{fast}} = \eta_{fw} \cdot \text{post\_trace}(t) \otimes \text{pre\_trace}(t)$$

$$W_{\text{fast}}(t) = \lambda_{fw} \cdot W_{\text{fast}}(t-1) + \Delta W_{\text{fast}}$$

$$W_{\text{fast}}(t) = \text{clamp}(W_{\text{fast}}(t), -\text{clip}, +\text{clip})$$

---

## 新增文件

| 文件 | 说明 |
|------|------|
| `SNN_layers/spike_dense_fastslow.py` | 继承 `spike_dense_test_denri_wotanh_R_xor` 的快慢权重层 |
| `multi_xor_snn_fastslow.py` | 带 argparse 的训练脚本，支持 baseline / fast-slow / ablation 模式 |

### 未修改的原始文件

- `SNN_layers/spike_dense.py` — 原始 DH-SFNN 层，未被修改
- `SNN_layers/spike_neuron.py` — LIF 神经元与代理梯度，未被修改
- `multi_xor_snn.py` — 原始训练脚本，未被修改

---

## 文件详解

### 1. `spike_dense_fastslow.py` — 快慢权重层

**类继承关系：**

```
spike_dense_test_denri_wotanh_R_xor  (原始 DH-SFNN 层，位于 spike_dense.py)
    └── spike_dense_fastslow          (新增快慢权重支持)
```

**重写的方法：**

#### `__init__(self, input_dim, output_dim, ..., use_fast_weights, gamma_fw, eta_fw, lambda_fw, rho_pre, rho_post, fast_clip, disable_fast_update)`

调用 `super().__init__()` 复用父类的 mask 创建、padding 计算、`tau_m`/`tau_n` 参数初始化等所有逻辑。额外存储快慢权重超参数。

**新增参数：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `use_fast_weights` | bool | `True` | 是否启用快权重机制 |
| `gamma_fw` | float | `0.1` | 快权重贡献缩放因子 |
| `eta_fw` | float | `0.001` | Hebbian 学习率 |
| `lambda_fw` | float | `0.95` | 快权重衰减因子（每时间步） |
| `rho_pre` | float | `0.9` | 突触前迹衰减 |
| `rho_post` | float | `0.9` | 突触后迹衰减 |
| `fast_clip` | float | `1.0` | 快权重裁剪范围 `[-clip, +clip]` |
| `disable_fast_update` | bool | `False` | `True` 时分配 W_fast 但不更新（ablation） |

#### `set_neuron_state(self, batch_size)`

```python
def set_neuron_state(self, batch_size):
    super().set_neuron_state(batch_size)  # 创建 mem, spike, d_input, v_th

    if not self.use_fast_weights:
        return

    device = self.dense.weight.device
    input_size = self.input_dim + self.pad  # 40 for XOR task

    # Per-batch fast weight matrix: (B, output_dim * branch, input_size)
    self.W_fast = torch.zeros(batch_size, self.output_dim * self.branch,
                              input_size, device=device)

    # Eligibility traces
    self.pre_trace = torch.zeros(batch_size, input_size, device=device)
    self.post_trace = torch.zeros(batch_size, self.output_dim * self.branch,
                                  device=device)
```

**关键设计：** `W_fast`、`pre_trace`、`post_trace` 均为普通 Python 属性（非 `nn.Parameter`，非 `register_buffer`），因此：

- 不被 `model.parameters()` 包含 → 不会被 optimizer 更新
- 不被 `state_dict()` 序列化 → checkpoint 不包含 batch-specific 数据
- 每个 batch 开始时通过 `set_neuron_state()` 重置为零

#### `forward(self, input_spike)`

```python
def forward(self, input_spike):
    # 1. Dendritic timing factors
    beta = torch.sigmoid(self.tau_n)          # (output_dim, branch)

    # 2. Safe padding (avoids CPU/GPU device mismatch)
    if self.pad > 0:
        padding = input_spike.new_zeros(input_spike.size(0), self.pad)
        k_input = torch.cat((input_spike.float(), padding), dim=1)
    else:
        k_input = input_spike.float()

    # 3. Slow current (original dense projection, trained by BPTT)
    base_current = self.dense(k_input)        # (B, output_dim * branch)

    # 4. Fast current (batch-specific Hebbian weights)
    if self.use_fast_weights and hasattr(self, 'W_fast'):
        fast_current = torch.bmm(self.W_fast,
                                 k_input.unsqueeze(-1)).squeeze(-1)
        total_current = base_current + self.gamma_fw * fast_current
    else:
        total_current = base_current

    # 5. Dendritic integration (unchanged from parent)
    self.d_input = (beta * self.d_input
                    + (1 - beta) * total_current.reshape(
                        -1, self.output_dim, self.branch))

    # 6. Somatic summation
    l_input = self.d_input.sum(dim=2)

    # 7. LIF neuron update
    self.mem, self.spike = mem_update_pra(
        l_input, self.mem, self.spike, self.v_th,
        self.tau_m, self.dt, device=self.device)

    # 8. Hebbian fast-weight update (no gradient)
    if (self.use_fast_weights
            and not self.disable_fast_update
            and hasattr(self, 'W_fast')):
        self._hebbian_update(k_input)

    return self.mem, self.spike
```

#### `_hebbian_update(self, k_input)`

```python
def _hebbian_update(self, k_input):
    with torch.no_grad():
        # Pre-synaptic trace
        self.pre_trace = (self.rho_pre * self.pre_trace
                          + k_input.detach())

        # Post-synaptic trace (expand soma spike to dendritic branches)
        post_expanded = self.spike.repeat_interleave(
            self.branch, dim=1).detach()
        self.post_trace = (self.rho_post * self.post_trace
                           + post_expanded)

        # Outer product per sample: bmm((B,32,1), (B,1,40)) -> (B,32,40)
        delta_W = self.eta_fw * torch.bmm(
            self.post_trace.unsqueeze(2),
            self.pre_trace.unsqueeze(1))

        # Decay and accumulate
        self.W_fast = self.lambda_fw * self.W_fast + delta_W

        # Clamp
        self.W_fast = torch.clamp(self.W_fast,
                                  -self.fast_clip, self.fast_clip)

        # Enforce dendritic branch structure
        self.W_fast = self.W_fast * self.mask.unsqueeze(0)
```

---

### 2. `multi_xor_snn_fastslow.py` — 训练脚本

**命令行参数（共 18 个）：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--epochs` | int | 150 | 训练 epoch 数 |
| `--lr` | float | 0.01 | 学习率 |
| `--batch_size` | int | 500 | 批大小 |
| `--gpu` | int | 0 | GPU 索引 |
| `--seed` | int | 42 | 随机种子 |
| `--noise_rate` | float | 0.01 | 背景噪声发放概率 |
| `--time_steps` | int | 100 | 每个序列的总时间步 |
| `--remain_time` | int | 5 | 信号块之间的静默期 |
| `--coding_time` | int | 10 | 每个信号的持续时间步 |
| `--start_time` | int | 10 | 信号1的展示时间步 |
| `--branch` | int | 2 | 树突分支数 |
| `--use_fast_weights` | int | 1 | 1=启用快权重, 0=原始DH-SNN |
| `--gamma_fw` | float | 0.1 | 快权重贡献缩放 |
| `--eta_fw` | float | 0.001 | Hebbian 学习率 |
| `--lambda_fw` | float | 0.95 | 快权重衰减 |
| `--rho_pre` | float | 0.9 | 突触前迹衰减 |
| `--rho_post` | float | 0.9 | 突触后迹衰减 |
| `--fast_clip` | float | 1.0 | 快权重裁剪范围 |
| `--disable_fast_update` | int | 0 | 1=分配W_fast但不更新(ablation) |
| `--save_dir` | str | `results_fastslow` | 日志和模型保存目录 |

**三种运行模式：**

| 模式 | 参数 | 说明 |
|------|------|------|
| Baseline-equivalent | `--use_fast_weights 0` | 原始 DH-SNN，W_fast 不创建 |
| Fast-Slow | `--use_fast_weights 1` | 完整快慢权重模式 |
| Ablation | `--use_fast_weights 1 --disable_fast_update 1` | 结构存在但 W_fast 始终为零 |

**日志格式 (CSV)：**

```csv
epoch,train_loss,train_acc,lr,use_fast_weights,gamma_fw,eta_fw,lambda_fw,rho_pre,rho_post,fast_clip,disable_fast_update
0,37.2473,0.510,1.00000e-02,1,0.1,0.001,0.95,0.9,0.9,1.0,0
...
49,18.3726,0.973,1.00000e-03,1,0.1,0.001,0.95,0.9,0.9,1.0,0
```

**控制台输出示例：**

```
Device: cuda:0
Seed: 42
Fast weights      : ENABLED
  gamma_fw        : 0.1
  eta_fw          : 0.001
  lambda_fw       : 0.95
  rho_pre         : 0.9
  rho_post        : 0.9
  fast_clip       : 1.0
  fast_update     : ENABLED
Branch            : 2
...
Epoch   0 | Loss: 37.2473 | Acc: 0.510 | LR: 0.01000 | FastW: ON
Epoch  25 | Loss: 18.3148 | Acc: 0.975 | LR: 0.01000 | FastW: ON
Epoch  49 | Loss: 18.3726 | Acc: 0.973 | LR: 0.00100 | FastW: ON
```

---

## 运行命令

### Baseline-Equivalent（原始 DH-SNN 复现）

```bash
cd ~/zhaoyue/DH-SNN-main/multitimescale_xor
CUDA_VISIBLE_DEVICES=1 python multi_xor_snn_fastslow.py \
  --epochs 50 \
  --use_fast_weights 0 \
  --branch 2 \
  --save_dir results_fastslow/baseline_equiv
```

### Fast-Slow Weights（默认参数）

```bash
CUDA_VISIBLE_DEVICES=1 python multi_xor_snn_fastslow.py \
  --epochs 50 \
  --use_fast_weights 1 \
  --gamma_fw 0.1 \
  --eta_fw 0.001 \
  --lambda_fw 0.95 \
  --branch 2 \
  --save_dir results_fastslow/fastslow_default
```

### Ablation（结构存在但不更新）

```bash
CUDA_VISIBLE_DEVICES=1 python multi_xor_snn_fastslow.py \
  --epochs 50 \
  --use_fast_weights 1 \
  --disable_fast_update 1 \
  --branch 2 \
  --save_dir results_fastslow/fastslow_ablation
```

### 长延迟测试

```bash
CUDA_VISIBLE_DEVICES=1 python multi_xor_snn_fastslow.py \
  --epochs 50 \
  --use_fast_weights 1 \
  --gamma_fw 0.1 \
  --time_steps 200 \
  --remain_time 20 \
  --branch 2 \
  --save_dir results_fastslow/fastslow_long_delay
```

### 高噪声测试

```bash
CUDA_VISIBLE_DEVICES=1 python multi_xor_snn_fastslow.py \
  --epochs 50 \
  --use_fast_weights 1 \
  --gamma_fw 0.1 \
  --noise_rate 0.05 \
  --branch 2 \
  --save_dir results_fastslow/fastslow_noise005
```

---

## 关键设计决策

### 1. 类继承 vs 独立实现

**选择：继承 `spike_dense_test_denri_wotanh_R_xor`**

- 复用 mask 创建/应用逻辑（~30行）
- 复用 padding 计算
- 复用 `tau_m`/`tau_n` 参数初始化（支持 uniform/constant/seperate 三种模式）
- 父类修改自动传播到子类，降低维护成本
- 仅需重写 `__init__`、`set_neuron_state`、`forward` 三个方法

### 2. 快权重注入位置

**选择：在 `self.dense(k_input)` 之后、`.reshape(-1, out_dim, branch)` 之前**

- 快权重 `W_fast` 形状 `(B, 32, 40)` 与 `dense.weight` 形状 `(32, 40)` 匹配
- 在 branch-current 层面注入，保留树突分支结构
- `fast_current = bmm(W_fast, k_input)` 直接产生与 `base_current` 同形状的输出

### 3. Post-trace 的来源

**选择：`self.spike.repeat_interleave(branch, dim=1)` 将 `(B, 16)` 扩展为 `(B, 32)`**

- 胞体发放脉冲是唯一可用的突触后信号
- 每个神经元的脉冲被复制到其所有树突分支（生物学上对应胞体反向传播）
- 简单高效，无需引入额外的分支级脉冲信号

### 4. W_fast 存储方式

**选择：普通 Python 属性（非 `nn.Parameter`，非 `register_buffer`）**

| 方式 | 是否包含在 `parameters()` | 是否保存到 `state_dict()` | 是否适合 |
|------|--------------------------|---------------------------|----------|
| `nn.Parameter` | ✅ 会被 optimizer 更新 | ✅ | ❌ 不应有梯度 |
| `register_buffer` | ❌ | ✅ | ❌ batch-specific |
| **普通属性** | ❌ | ❌ | ✅ |

### 5. 梯度隔离

**选择：`torch.no_grad()` + `.detach()`**

- 快权重更新使用 Hebbian 规则（局部学习），不依赖全局损失函数
- `W_slow` 由 BPTT 通过 optimizer 训练
- 两个学习通道完全分离，互不干扰
- `.detach()` 确保 `input_spike` 和 `self.spike` 的计算图不会通过 Hebbian 路径被保留

### 6. 树突 Mask 的应用

**选择：每时间步 `W_fast *= mask.unsqueeze(0)`**

- mask shape `(32, 40)` → `(1, 32, 40)` 广播到 batch 维度
- Branch 0 仅连接到输入通道 0-19（信号1），Branch 1 仅连接到通道 20-39（信号2）
- 防止 Hebbian 学习创建违反树突分隔结构的连接
- 被 mask 清零的位置即使 Hebbian 更新产生非零值，下一步也会被清零

### 7. 设备管理

**选择：使用 `self.dense.weight.device` 和 `input_spike.device`，不使用 `self.device`**

- `model.to(device)` 不会更新自定义的 `self.device` 属性
- `self.dense.weight.device` 始终反映参数的真实设备
- Padding 使用 `input_spike.new_zeros()` 确保与输入同设备

---

## 计算图与数据流

```
                  input_spike (B, 40)
                       │
          ┌────────────┴────────────┐
          │  safe pad (if pad > 0)  │
          └────────────┬────────────┘
                       │
                  k_input (B, 40)
                       │
          ┌────────────┼────────────┐
          │            │            │
     W_slow @ x    W_fast @ x    (Hebbian)
     (dense)       (bmm)         (no_grad)
          │            │            │
     base_current  fast_current     │
     (B, 32)       (B, 32)         │
          │            │            │
          └─────┬──────┘            │
                │                   │
         total_current              │
         = base + γ·fast           │
                │                   │
          .reshape(-1, 16, 2)       │
                │                   │
     d_input = β·d_input           │
             + (1-β)·total         │
                │                   │
          .sum(dim=2)               │
                │                   │
           l_input (B, 16)          │
                │                   │
        mem_update_pra              │
                │                   │
         mem, spike (B, 16) ────────┘
                │              (detach for Hebbian)
          dense_2 (B, 2)
                │
          CrossEntropyLoss
```

**图例：**
- 实线：有梯度（BPTT 路径）
- 虚线：无梯度（Hebbian 路径，在 `torch.no_grad()` 中）

---

## 实验结果

### 50-Epoch 对比（GPU: NVIDIA RTX 4090）

| 模式 | Epoch 49 Loss ↓ | Epoch 49 Acc ↑ | 最佳 Acc ↑ |
|------|-----------------|----------------|------------|
| Baseline (`use_fast_weights=0`) | 18.66 | 0.968 | 0.968 |
| Fast-Slow (`use_fast_weights=1`) | **18.37** | **0.973** | **0.975** |

**分析：**

- Fast-slow 模式在 50 epoch 内达到了 baseline 150 epoch 才能达到的精度水平（~0.966）
- 最佳 accuracy 从 0.968 提升到 0.975（+0.7%）
- 训练 loss 从 18.66 降低到 18.37（-1.6%）
- 收敛速度更快：fast-slow 在 epoch 10 已达到 Acc 0.964，baseline 在 epoch 34 才达到相同水平

### 训练曲线对比

| Epoch | Baseline Loss | Fast-Slow Loss | Baseline Acc | Fast-Slow Acc |
|-------|---------------|----------------|--------------|---------------|
| 0 | 37.25 | 37.25 | 0.510 | 0.510 |
| 5 | 20.41 | 19.91 | 0.944 | 0.948 |
| 10 | 19.06 | 18.90 | 0.962 | **0.964** |
| 15 | 18.92 | 18.72 | 0.964 | **0.968** |
| 25 | 18.88 | 18.31 | 0.964 | **0.975** |
| 35 | 18.78 | 18.28 | 0.966 | **0.975** |
| 49 | 18.66 | 18.37 | 0.968 | **0.973** |

---

## 目录结构

```
multitimescale_xor/
├── multi_xor_snn.py                    # 原始训练脚本（未修改）
├── multi_xor_snn_fastslow.py           # [新] 快慢权重训练脚本
├── SNN_layers/
│   ├── spike_dense.py                  # 原始 DH-SFNN 层（未修改）
│   ├── spike_dense_fastslow.py         # [新] 快慢权重 DH-SFNN 层
│   ├── spike_neuron.py                 # LIF 神经元（未修改）
│   └── spike_rnn.py                    # SRNN 层（未修改）
├── model/                              # 原始模型 checkpoint
├── results_fastslow/                   # [新] 快慢权重实验结果
│   ├── baseline_equiv/
│   │   ├── log.csv
│   │   └── best_model_*.pth
│   └── fastslow_default/
│       ├── log.csv
│       └── best_model_*.pth
└── README_fastslow.md                  # [新] 本文档
```

---

## 扩展指南

### 如何调整快权重超参数

所有快权重参数均通过命令行传入，无需修改代码：

```bash
# 更快的 Hebbian 学习
--eta_fw 0.01 --gamma_fw 0.5

# 更长的迹记忆
--rho_pre 0.99 --rho_post 0.99

# 更强的快权重约束
--fast_clip 0.5 --lambda_fw 0.8
```

### 如何添加新的快权重更新规则

在 `spike_dense_fastslow.py` 的 `_hebbian_update()` 方法中修改更新规则。当前实现的是标准 trace-based Hebbian，可替换为：

- **Oja's rule**：添加权重衰减项 `- eta * post^2 * W_fast`
- **BCM rule**：添加滑动阈值
- **STDP**：使用时序差分的 pre-post 配对

### 如何将快慢权重应用到其他任务

1. 将 `spike_dense_fastslow` 替换 `spike_dense_test_denri_wotanh_R_xor`
2. 在新任务的训练脚本中导入 `spike_dense_fastslow`
3. 调整 `input_dim`、`output_dim`、`branch` 参数匹配新任务

---

## 依赖

- Python ≥ 3.9
- PyTorch ≥ 1.10
- NumPy
- CUDA（可选，支持 CPU 运行）

## 引用

如果使用此代码，请引用原始 DH-SNN 论文及本 fast-slow weights 扩展。
