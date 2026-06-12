# BUG: GPU 模型加载后 segfault — 需要 train+eval 同进程

## 环境

- PyTorch 2.4.0+cu121, Python 3.9, CUDA driver 595, GPU RTX 4090
- 项目路径：`~/zhaoyue/DH-SNN-main/SHD`
- 关键文件：`main_dense_fastslow.py`（训练脚本）, `eval_simple.py`（评估脚本）

## 现象

1. **训练正常**：`python main_dense_fastslow.py --epochs 20 ...` 可以稳定跑完 20 epochs，GPU 无任何错误，checkpoint 正确保存为 `model_final.pth`（727KB，7 个 key 全部匹配）。
2. **加载崩溃**：在新 Python 进程中 `torch.load(ckpt)` + `model.load_state_dict()` + `model.to('cuda:0')` + `model(x)` → **segfault (exit 139)**，无 Python traceback。用 `map_location='cpu'` 或 `'cuda:0'` 都一样。
3. **9% 准确率**：如果加载没 segfault（CPU map_location 偶尔能过），模型输出准确率仅 ~9%（随机水平=5%），说明 state_dict 虽然 key 匹配但某种原因权重未生效。

## 根因分析

CUDA 上下文在跨进程时不稳定。训练进程创建的 checkpoint，在新的 Python 进程里加载到 GPU 后，CUDA 内部状态不一致，导致 segfault 或权重失效。这是 PyTorch/CUDA 的已知问题，在此环境中无法通过常规手段解决。

## 已验证失效的方案

- `map_location='cpu'` 加载后再 `.to(device)` — segfault
- `map_location=device` 直接加载 — segfault
- `torch.cuda.empty_cache()` 前后 — 无效
- `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512` — 无效
- 升级 PyTorch 版本 — 已从 1.12→2.0→2.4，问题减轻但未根除

## 唯一有效方案：train + eval 同进程

训练和评估必须在**同一个 Python 进程**中完成，不经过 checkpoint 磁盘读写。`formal_gpu_v1` 实验成功正是因为所有 mode 在一个 Python 脚本里串行跑完。

## 需要的修改

修改 `main_dense_fastslow.py`，在 `train()` 函数训练完成后、return 之前，直接原地做鲁棒性评估：

1. `train()` 函数返回 model 对象（而不是 `best_test_acc` float）
2. 训练循环结束后、return 之前，插入评估代码：
   - Clean 评估
   - 噪声评估（4 个条件：drop 0.1, insert 0.002, jitter 2, channel_dropout 0.1）
   - 语速评估（3 个条件：speed 0.85, 1.00, 1.15）
   - 每个条件保存结果到 CSV
3. 噪声生成函数在 `evaluate_shd_robustness.py` 中（`apply_noise`, `apply_speed`），可直接 import
4. 评估时直接用训练完的 model（内存中，不加载 checkpoint），做 `model.eval()` + `torch.no_grad()` 推理
5. 新增 CLI 参数控制是否跑 eval：`--run_robustness_eval 1`，以及 `--eval_save_root`

## 参考代码片段

训练流程（`main_dense_fastslow.py` 的 `train()` 函数末尾）：

```python
# ... 训练循环结束 ...

# ---- 如果启用，原地做鲁棒性评估 ----
if args.run_robustness_eval:
    from evaluate_shd_robustness import apply_noise, apply_speed
    from eval_simple import eval_acc, NoisyDS, SpeedDS
    
    model.eval()
    test_ds = SHDDataset(test_dir)
    clean_loader = DataLoader(test_ds, ...)
    clean_acc = eval_acc(model, clean_loader, device)
    
    for nt, nl in [('drop',0.10),('insert',0.002),('jitter',2),('channel_dropout',0.10)]:
        noisy_ds = NoisyDS(test_ds, nt, nl, args.seed)
        noisy_loader = DataLoader(noisy_ds, ...)
        noisy_acc = eval_acc(model, noisy_loader, device)
        # 保存到 args.eval_save_root / noise / args.mode_name / ...
    
    for sf in [0.85, 1.00, 1.15]:
        speed_ds = SpeedDS(test_ds, sf)
        # ... 同上 ...
    
    # 不需要 torch.save/load，直接用内存中的 model

return model  # 改：返回 model 而不是 best_test_acc
```

## 评估函数 `eval_acc`（放在 `main_dense_fastslow.py` 中）

```python
def eval_acc(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            model.dense_1.apply_mask()
            B, T = x.shape[0], x.shape[1]
            model.dense_1.set_neuron_state(B)
            model.dense_2.set_neuron_state(B)
            output = torch.zeros(B, 20, device=device)
            for t in range(T):
                _, spike = model.dense_1.forward(x[:, t, :])
                mem = model.dense_2.forward(spike)
                if t > 10:
                    output += torch.softmax(mem, dim=1)
            _, pred = torch.max(output, 1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total
```

## 噪声扰动函数（从 `evaluate_shd_robustness.py` 复制或用现有 import）

```python
def apply_noise(x, noise_type, noise_level, seed=None):
    """x: (T, C) float tensor, binary spike data."""
    if seed is not None: torch.manual_seed(seed)
    T, C = x.shape; x_out = x.clone()
    if noise_type == 'drop':
        spike_mask = x_out > 0
        x_out[spike_mask & (torch.rand(T, C) < noise_level)] = 0
    elif noise_type == 'insert':
        silent = x_out == 0
        x_out[silent & (torch.rand(T, C) < noise_level)] = 1.0
    elif noise_type == 'jitter':
        spike_t, spike_c = torch.where(x_out > 0)
        if len(spike_t) > 0:
            jitter = torch.randint(-int(noise_level), int(noise_level)+1, (len(spike_t),))
            new_t = (spike_t + jitter).clamp(0, T-1)
            x_out[:] = 0; x_out[new_t, spike_c] = 1.0
    elif noise_type == 'channel_dropout':
        n_drop = int(C * noise_level)
        drop_ch = torch.randperm(C)[:n_drop]
        x_out[:, drop_ch] = 0
    return x_out

def apply_speed(x, speed_factor):
    T, C = x.shape
    new_T = max(1, int(round(T * speed_factor)))
    new_x = torch.zeros(new_T, C)
    for t in range(T):
        if x[t].sum() > 0:
            new_t = min(int(round(t * speed_factor)), new_T - 1)
            new_x[new_t] = (new_x[new_t] > 0) | (x[t] > 0)  # bool OR, then convert
    return new_x.float()
```

## 验证标准

修改完成后，运行以下命令应该无 segfault，且输出合理的准确率（>80%）：

```bash
cd ~/zhaoyue/DH-SNN-main/SHD
conda activate dhsnn
CUDA_VISIBLE_DEVICES=0 python main_dense_fastslow.py \
  --epochs 20 --seed 0 --batch_size 32 --device cuda --gpu_id 0 \
  --use_fast_weights 0 --mask_type random \
  --train_dir ~/zhaoyue/DH-SNN-main/data/SHD/train_1ms \
  --test_dir ~/zhaoyue/DH-SNN-main/data/SHD/test_1ms \
  --save_dir results_shd/test_eval/train \
  --run_robustness_eval 1 \
  --eval_save_root results_shd/test_eval
```

期望输出例：
```
Epoch  19 | Loss: 0.1116 | Train: 0.9633 | Test: 0.8260 | ...
Final: best_test_acc=0.8660
Clean: 0.86...
drop 0.1: clean=0.86... noisy=0.75... drop=0.11...
  ...
ALL DONE
```
