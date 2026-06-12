#!/bin/bash
# SHD Full Robustness Experiment
# Noise + Speed + Speaker Adaptation
# Launch: setsid bash run_robustness_full.sh > /dev/null 2>&1 &

set -e
cd /home/zy/zhaoyue/DH-SNN-main/SHD
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dhsnn
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export CUDA_VISIBLE_DEVICES=0

SAVE_ROOT="results_shd/robustness_v1"
TRAIN_DIR="$HOME/zhaoyue/DH-SNN-main/data/SHD/train_1ms"
TEST_DIR="$HOME/zhaoyue/DH-SNN-main/data/SHD/test_1ms"
EPOCHS=20
BATCH=32
SEED=0

mkdir -p "$SAVE_ROOT"
LOG="$SAVE_ROOT/_progress.log"

MODES=(
  "baseline_slow_only:--use_fast_weights 0 --mask_type random --gamma_fw 0.1 --eta_fw 0.001"
  "fastslow_default:--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random"
  "gamma_zero_control:--use_fast_weights 1 --gamma_fw 0.0 --eta_fw 0.001 --mask_type random"
  "eta_zero_control:--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.0 --mask_type random"
  "fastslow_random_mask:--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type random"
  "fastslow_block_mask:--use_fast_weights 1 --gamma_fw 0.1 --eta_fw 0.001 --mask_type block"
)

# ========== TRAIN ONCE per mode, then evaluate all conditions ==========
train_and_eval() {
  local MODE=$1; local FW_ARGS=$2
  echo "[$(date)] TRAIN $MODE" | tee -a "$LOG"

  # Train once, save to tmp checkpoint
  local CKPT="/tmp/shd_ckpt_${MODE}.pth"
  if [ ! -f "$CKPT" ]; then
    python -c "
import torch, sys, os, json
sys.argv = ['eval','--epochs','$EPOCHS','--seed','$SEED','--batch_size','$BATCH',
            '--device','cuda','--gpu_id','0','--mode','$MODE',
            '--train_dir','$TRAIN_DIR','--test_dir','$TEST_DIR',
            '--save_dir','/tmp/shd_train_$MODE'] + '$FW_ARGS'.split()
from evaluate_shd_robustness import parse_args, train_model
args = parse_args()
import os; os.makedirs(args.save_dir, exist_ok=True)
device = torch.device('cuda:0')
model = train_model(args, device)
torch.save(model.state_dict(), '$CKPT')
print('Model saved to $CKPT')
" >> "$SAVE_ROOT/train_${MODE}.out" 2>&1
  fi

  # ---- A. CLEAN evaluation ----
  echo "[$(date)] CLEAN $MODE" | tee -a "$LOG"
  python -c "
import torch, sys, json, csv, os, numpy as np
sys.argv = ['eval','--epochs','$EPOCHS','--seed','$SEED','--batch_size','$BATCH',
            '--device','cuda','--gpu_id','0','--mode','$MODE',
            '--train_dir','$TRAIN_DIR','--test_dir','$TEST_DIR',
            '--save_dir','$SAVE_ROOT/clean/$MODE/seed$SEED',
            '--perturbation','none','--log_fast_diag','1'] + '$FW_ARGS'.split()
from evaluate_shd_robustness import parse_args, train_model, SHDModel, evaluate_with_diag, SHDDataset, collate_variable_length, apply_noise, NoisyDataset
from torch.utils.data import DataLoader
args = parse_args()
device = torch.device('cuda:0')
torch.cuda.set_device(device)
model = SHDModel(device=device, use_fast_weights=bool(args.use_fast_weights),
    gamma_fw=args.gamma_fw, eta_fw=args.eta_fw, lambda_fw=args.lambda_fw,
    rho_pre=args.rho_pre, rho_post=args.rho_post, fast_clip=args.fast_clip,
    disable_fast_update=bool(args.disable_fast_update), mask_type=args.mask_type)
model.load_state_dict(torch.load('/tmp/shd_ckpt_${MODE}.pth', map_location=device))
model.to(device)
test_ds = SHDDataset(os.path.expanduser(args.test_dir))
loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
acc, diag = evaluate_with_diag(model, loader, device, collect_diag=args.log_fast_diag)
os.makedirs(args.save_dir, exist_ok=True)
with open(os.path.join(args.save_dir,'robustness_result.csv'),'w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=['perturbation','test_acc','clean_acc','acc_drop'])
    w.writeheader(); w.writerow({'perturbation':'clean','test_acc':acc,'clean_acc':acc,'acc_drop':0})
print(f'Clean acc: {acc:.4f}')
" >> "$SAVE_ROOT/eval_${MODE}.out" 2>&1

  # ---- B. NOISE evaluation (type-specific levels) ----
  local NOISE_TYPES=("drop:0.05" "drop:0.10" "drop:0.20" "drop:0.30"
                     "insert:0.001" "insert:0.002" "insert:0.005" "insert:0.01"
                     "jitter:1" "jitter:2" "jitter:5" "jitter:10"
                     "channel_dropout:0.05" "channel_dropout:0.10" "channel_dropout:0.20"
                     "mixed:0")
  for nt_level in "${NOISE_TYPES[@]}"; do
    local NT="${nt_level%%:*}"; local NL="${nt_level##*:}"
    echo "[$(date)] NOISE $MODE $NT $NL" | tee -a "$LOG"
    python -c "
import torch, sys, csv, os
sys.argv = ['eval','--epochs','$EPOCHS','--seed','$SEED','--batch_size','$BATCH',
            '--device','cuda','--gpu_id','0','--mode','$MODE',
            '--train_dir','$TRAIN_DIR','--test_dir','$TEST_DIR',
            '--save_dir','$SAVE_ROOT/noise/$MODE/seed$SEED/${NT}_${NL}',
            '--perturbation','noise','--noise_type','$NT','--noise_levels','$NL',
            '--log_fast_diag','1'] + '$FW_ARGS'.split()
from evaluate_shd_robustness import *
args = parse_args()
device = torch.device('cuda:0'); torch.cuda.set_device(device)
model = SHDModel(device=device, use_fast_weights=bool(args.use_fast_weights),
    gamma_fw=args.gamma_fw, eta_fw=args.eta_fw, lambda_fw=args.lambda_fw,
    rho_pre=args.rho_pre, rho_post=args.rho_post, fast_clip=args.fast_clip,
    disable_fast_update=bool(args.disable_fast_update), mask_type=args.mask_type)
model.load_state_dict(torch.load('/tmp/shd_ckpt_${MODE}.pth', map_location=device))
model.to(device)
test_dir = os.path.expanduser(args.test_dir)
test_ds = SHDDataset(test_dir)
noisy_ds = NoisyDataset(test_ds, args.noise_type, args.noise_levels[0], seed=args.seed)
loader = DataLoader(noisy_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
clean_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
acc, diag = evaluate_with_diag(model, loader, device, collect_diag=args.log_fast_diag)
clean_acc, _ = evaluate_with_diag(model, clean_loader, device, collect_diag=False)
os.makedirs(args.save_dir, exist_ok=True)
with open(os.path.join(args.save_dir,'robustness_result.csv'),'w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=['perturbation','noise_type','noise_level','test_acc','clean_acc','acc_drop'])
    w.writeheader(); w.writerow({'perturbation':'noise','noise_type':args.noise_type,'noise_level':args.noise_levels[0],'test_acc':acc,'clean_acc':clean_acc,'acc_drop':clean_acc-acc})
print(f'{args.noise_type} {args.noise_levels[0]}: clean={clean_acc:.4f} noisy={acc:.4f} drop={clean_acc-acc:.4f}')
" >> "$SAVE_ROOT/eval_${MODE}.out" 2>&1
  done

  # ---- C. SPEED evaluation ----
  for SF in 0.70 0.85 1.00 1.15 1.30; do
    echo "[$(date)] SPEED $MODE $SF" | tee -a "$LOG"
    python -c "
import torch, sys, csv, os
sys.argv = ['eval','--epochs','$EPOCHS','--seed','$SEED','--batch_size','$BATCH',
            '--device','cuda','--gpu_id','0','--mode','$MODE',
            '--train_dir','$TRAIN_DIR','--test_dir','$TEST_DIR',
            '--save_dir','$SAVE_ROOT/speed/$MODE/seed$SEED/speed_${SF}',
            '--perturbation','speed','--speed_factors','${SF}',
            '--log_fast_diag','1'] + '$FW_ARGS'.split()
from evaluate_shd_robustness import *
args = parse_args()
device = torch.device('cuda:0'); torch.cuda.set_device(device)
model = SHDModel(device=device, use_fast_weights=bool(args.use_fast_weights),
    gamma_fw=args.gamma_fw, eta_fw=args.eta_fw, lambda_fw=args.lambda_fw,
    rho_pre=args.rho_pre, rho_post=args.rho_post, fast_clip=args.fast_clip,
    disable_fast_update=bool(args.disable_fast_update), mask_type=args.mask_type)
model.load_state_dict(torch.load('/tmp/shd_ckpt_${MODE}.pth', map_location=device))
model.to(device)
test_dir = os.path.expanduser(args.test_dir)
test_ds = SHDDataset(test_dir)
speed_ds = SpeedDataset(test_ds, args.speed_factors[0])
loader = DataLoader(speed_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
clean_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_variable_length)
acc, diag = evaluate_with_diag(model, loader, device, collect_diag=args.log_fast_diag)
clean_acc, _ = evaluate_with_diag(model, clean_loader, device, collect_diag=False)
os.makedirs(args.save_dir, exist_ok=True)
with open(os.path.join(args.save_dir,'robustness_result.csv'),'w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=['perturbation','speed_factor','test_acc','clean_acc','acc_drop'])
    w.writeheader(); w.writerow({'perturbation':'speed','speed_factor':args.speed_factors[0],'test_acc':acc,'clean_acc':clean_acc,'acc_drop':clean_acc-acc})
print(f'Speed {args.speed_factors[0]}: clean={clean_acc:.4f} speed_acc={acc:.4f} drop={clean_acc-acc:.4f}')
" >> "$SAVE_ROOT/eval_${MODE}.out" 2>&1
  done

  # ---- D. SPEAKER ADAPTATION ----
  echo "[$(date)] SPEAKER $MODE" | tee -a "$LOG"
  for SS in 0 1 3 5 10; do
    for AM in reset_per_utterance carry_within_speaker; do
      python -c "
import torch, sys, csv, os, json, numpy as np
sys.argv = ['eval','--epochs','$EPOCHS','--seed','$SEED','--batch_size','1',
            '--device','cuda','--gpu_id','0','--mode','$MODE',
            '--train_dir','$TRAIN_DIR','--test_dir','$TEST_DIR',
            '--save_dir','$SAVE_ROOT/speaker_adapt/$MODE/seed$SEED',
            '--perturbation','speaker_adapt','--support_sizes','${SS}',
            '--speaker_adapt_modes','${AM}','--log_fast_diag','0'] + '$FW_ARGS'.split()
from evaluate_shd_robustness import *
args = parse_args()
device = torch.device('cuda:0'); torch.cuda.set_device(device)
model = SHDModel(device=device, use_fast_weights=bool(args.use_fast_weights),
    gamma_fw=args.gamma_fw, eta_fw=args.eta_fw, lambda_fw=args.lambda_fw,
    rho_pre=args.rho_pre, rho_post=args.rho_post, fast_clip=args.fast_clip,
    disable_fast_update=bool(args.disable_fast_update), mask_type=args.mask_type)
model.load_state_dict(torch.load('/tmp/shd_ckpt_${MODE}.pth', map_location=device))
model.to(device)
test_dir = os.path.expanduser(args.test_dir)
spk_map = load_speaker_map(os.path.join(os.path.dirname(test_dir),'shd_test.h5'), test_dir)
from collections import defaultdict
spk_samples = defaultdict(list)
for fname in sorted([os.path.join(test_dir,f) for f in os.listdir(test_dir) if f.endswith('.npy')]):
    spk = spk_map.get(fname,-1)
    if spk >= 0: spk_samples[spk].append(fname)
query_accs = []
for spk_id, files in spk_samples.items():
    if len(files) < ${SS} + 1: continue
    support_files = files[:${SS}]; query_files = files[${SS}:]
    if '${AM}' == 'reset_per_utterance':
        q_acc = _eval_files(model, query_files, device, reset_each=True)
    else:
        _eval_files(model, support_files, device, reset_each=False, start_reset=True)
        q_acc = _eval_files(model, query_files, device, reset_each=False, start_reset=False)
    query_accs.append(q_acc)
os.makedirs(args.save_dir, exist_ok=True)
res_file = os.path.join(args.save_dir, f'adapt_ss${SS}_${AM}.csv')
mean_acc = np.mean(query_accs) if query_accs else 0
with open(res_file,'w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=['support_size','adapt_mode','query_acc','n_speakers'])
    w.writeheader(); w.writerow({'support_size':${SS},'adapt_mode':'${AM}','query_acc':mean_acc,'n_speakers':len(query_accs)})
print(f'Speaker adapt SS={${SS}} {${AM}}: query_acc={mean_acc:.4f}')
" >> "$SAVE_ROOT/eval_${MODE}.out" 2>&1
    done
  done
}

# ========== MAIN ==========
echo "=== START $(date) ===" > "$LOG"
for mode_fw in "${MODES[@]}"; do
  MODE="${mode_fw%%:*}"; FW="${mode_fw##*:}"
  train_and_eval "$MODE" "$FW"
done
echo "[$(date)] ALL DONE" | tee -a "$LOG"
