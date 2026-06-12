# Stage 1 Pendulum-v1 Imitation Report

## Purpose

This stage tests whether the current fast-slow SNN actor can learn a low-dimensional continuous state to continuous action mapping before attempting end-to-end RL. Pendulum-v1 is used because it is small, deterministic enough for fast iteration, and has a continuous torque action.

## Expert Policy Quality

Expert mean return: -1204.914 over 5 episodes.

## Dataset Statistics

Train split: 20 episodes, 4000 steps, return mean -1143.417.

## Student Imitation and Clean Rollout Results

| mode | action_mse | return_mean | fast_current_ratio_mean | W_fast_norm_mean |
| --- | --- | --- | --- | --- |
| eta_zero_control | 0.0044 | -1254.7499 | 0.0000 | 0.0000 |
| gamma_zero_control | 0.0044 | -1254.7499 | 14.6801 | 30.6846 |
| mlp_student | 0.0022 | -1254.0013 | nan | nan |
| snn_fastslow_random_mask | 0.0043 | -1243.4488 | 21.9737 | 44.6259 |
| snn_slow_only | 0.0044 | -1254.7499 | 0.0000 | 0.0000 |

## Robustness Results

| condition | value | mode | return_mean | action_smoothness | fast_current_ratio_mean |
| --- | --- | --- | --- | --- | --- |
| delay | 2.0000 | eta_zero_control | -1246.7004 | 0.0185 | 0.0000 |
| delay | 2.0000 | gamma_zero_control | -1246.7004 | 0.0185 | 14.6446 |
| delay | 2.0000 | mlp_student | -1270.7447 | 0.0165 | nan |
| delay | 2.0000 | snn_fastslow_random_mask | -1238.2844 | 0.0167 | 21.9055 |
| delay | 2.0000 | snn_slow_only | -1246.7004 | 0.0185 | 0.0000 |
| dynamics_gravity | 1.2000 | eta_zero_control | -1149.5093 | 0.0275 | 0.0000 |
| dynamics_gravity | 1.2000 | gamma_zero_control | -1149.5093 | 0.0275 | 14.6327 |
| dynamics_gravity | 1.2000 | mlp_student | -1159.7775 | 0.0243 | nan |
| dynamics_gravity | 1.2000 | snn_fastslow_random_mask | -1213.2914 | 0.0194 | 21.7414 |
| dynamics_gravity | 1.2000 | snn_slow_only | -1149.5093 | 0.0275 | 0.0000 |
| dynamics_torque | 0.8000 | eta_zero_control | -1254.7499 | 0.0191 | 0.0000 |
| dynamics_torque | 0.8000 | gamma_zero_control | -1254.7499 | 0.0191 | 14.6801 |
| dynamics_torque | 0.8000 | mlp_student | -1254.0013 | 0.0170 | nan |
| dynamics_torque | 0.8000 | snn_fastslow_random_mask | -1243.4488 | 0.0168 | 21.9737 |
| dynamics_torque | 0.8000 | snn_slow_only | -1254.7499 | 0.0191 | 0.0000 |
| hold | 0.2000 | eta_zero_control | -1251.7911 | 0.0190 | 0.0000 |
| hold | 0.2000 | gamma_zero_control | -1251.7911 | 0.0190 | 14.6131 |
| hold | 0.2000 | mlp_student | -1259.0061 | 0.0170 | nan |
| hold | 0.2000 | snn_fastslow_random_mask | -1227.2008 | 0.0175 | 21.9078 |
| hold | 0.2000 | snn_slow_only | -1251.7911 | 0.0190 | 0.0000 |
| noise | 0.0500 | eta_zero_control | -1255.4652 | 0.0202 | 0.0000 |
| noise | 0.0500 | gamma_zero_control | -1255.4652 | 0.0202 | 14.6693 |
| noise | 0.0500 | mlp_student | -1254.5205 | 0.0179 | nan |
| noise | 0.0500 | snn_fastslow_random_mask | -1244.7812 | 0.0178 | 21.9490 |
| noise | 0.0500 | snn_slow_only | -1255.4652 | 0.0202 | 0.0000 |

## Pairwise Comparisons

| comparison | clean_action_mse_delta | clean_return_delta | robust_return_delta_mean |
| --- | --- | --- | --- |
| snn_fastslow_random_mask vs snn_slow_only | -0.0000 | 11.3011 | -1.7581 |
| gamma_zero_control vs snn_slow_only | 0.0000 | 0.0000 | 0.0000 |
| eta_zero_control vs snn_slow_only | 0.0000 | 0.0000 | 0.0000 |
| mlp_student vs snn_slow_only | -0.0021 | 0.7486 | -7.9668 |
| mlp_student vs snn_fastslow_random_mask | -0.0021 | -10.5525 | -6.2087 |

## Interpretation

All conclusions from a single seed are preliminary evidence only. Fast-slow is considered better than slow-only only when it improves both held-out action MSE or online return in the relevant condition. Gamma-zero and eta-zero controls help identify whether benefits come from fast current injection or fast-weight updates.

## Next Step

If smoke and formal seed-0 runs are stable, the next controlled step is either LunarLanderContinuous imitation or PPO/SAC fine-tuning from the imitation actor. PPO/SAC SNN training should remain a separate Stage 2 experiment.
