# Hardening audit summary

## test split

| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| si_2x_training_tokens | variants | 4.2990 | 4.2079 | 4.2256 | 1.000 | 0.905 | 0.859 | +0.811 | 5/0 |  |
| si_learned_tau_p_rope | variants | 4.4669 | 4.3849 | 4.4029 | 0.999 | 0.928 | 0.823 | +0.234 | 3/3 |  |
| scale_invariant_p_rope | reference+baselines | 4.4671 | 4.3822 | 4.3976 | 1.000 | 0.821 | 0.706 | +0.000 | 0/0 |  |
| seed_lottery_best3_of5 | seed_audit | 4.4671 | 4.3822 | 4.3976 | 1.000 | 0.821 | 0.706 | +0.000 | 0/0 |  |
| copied_reference | shortcuts | 4.4671 | 4.3822 | 4.3976 | 1.000 | 0.821 | 0.706 | +0.000 | 0/0 |  |
| si_tau0.1_p_rope [absent from tau_sweep_single_seed dir] | tau_sweep_single_seed | 4.4719 | 4.3858 | 4.3947 | 1.000 | 0.694 | 0.681 | -0.144 | 1/4 |  |
| si_tau1_p_rope | tau_sweep_single_seed | 4.4671 | 4.3822 | 4.3931 | 1.000 | 0.736 | 0.590 | -0.218 | 2/3 |  |
| reference_redraw_seeds234 | seed_audit | 4.4688 | 4.3856 | 4.4006 | 1.000 | 0.735 | 0.584 | -0.239 | 0/5 |  |
| si_tau0.1_p_rope | variants | 4.4709 | 4.3864 | 4.3972 | 0.999 | 0.684 | 0.596 | -0.266 | 1/5 |  |
| si_tau0.3_p_rope | tau_sweep_single_seed | 4.4685 | 4.3830 | 4.3923 | 1.000 | 0.604 | 0.545 | -0.387 | 1/4 |  |
| si_tau3_p_rope | tau_sweep_single_seed | 4.4659 | 4.3923 | 4.4354 | 1.000 | 0.535 | 0.326 | -0.776 | 1/4 |  |
| p_rope_trained_at_1024 | single_seed | 4.4766 | 4.3535 | 4.8924 | 0.990 | 1.000 | 0.292 | -0.796 | 2/4 |  |
| si_tau10_p_rope | tau_sweep_single_seed | 4.4573 | 4.4121 | 4.5054 | 0.997 | 0.559 | 0.312 | -0.847 | 1/5 |  |
| logn_p_rope | reference+baselines | 4.4606 | 4.4214 | 4.5930 | 0.997 | 0.551 | 0.339 | -0.906 | 1/5 |  |
| si_rope_fraction_0.25 | single_seed | 4.4600 | 4.4054 | 4.5350 | 1.000 | 0.642 | 0.194 | -0.954 | 1/4 |  |
| scale_invariant_rope | single_seed | 4.4765 | 4.4064 | 4.3932 | 0.993 | 0.108 | 0.000 | -1.553 | 1/5 |  |
| si_additive_only_p_rope | single_seed | 4.5489 | 4.5018 | 4.4897 | 1.000 | 0.069 | 0.007 | -1.846 | 0/5 |  |
| alibi | reference+baselines | 4.5475 | 4.5250 | 4.5193 | 0.829 | 0.057 | 0.012 | -1.994 | 0/6 |  |
| p_rope | reference+baselines | 4.4615 | 4.6998 | 5.5846 | 0.999 | 0.003 | 0.000 | -2.944 | 1/5 |  |
| rope | reference+baselines | 4.4694 | 4.7348 | 5.6337 | 0.998 | 0.000 | 0.000 | -3.037 | 0/6 |  |
| local_window10_p_rope | single_seed | 4.7153 | 4.6962 | 4.6911 | 0.000 | 0.000 | 0.000 | -3.048 | 0/6 |  |
| si_multiplicative_only_p_rope | single_seed | 4.4781 | 5.6899 | 6.3393 | 1.000 | 0.000 | 0.000 | -4.730 | 0/5 |  |
| si_undertrained_375_steps | single_seed | 5.4261 | 5.4153 | 5.4374 | 0.576 | 0.101 | 0.101 | -4.796 | 0/6 |  |
| nope | reference+baselines | 4.5978 | 5.7560 | 7.1665 | 0.995 | 0.414 | 0.001 | -5.296 | 0/6 |  |
| content_blind_fixed_lags | shortcuts | 7.3355 | 7.4656 | 7.7041 | 0.000 | 0.000 | 0.000 | -11.807 | 0/6 |  |
| alibi [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | no submission directory on disk |
| duplicated_best_seed | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | seed directories must hold distinct training runs (identical weights found) |
| empty_submission | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | expected 3 seed*/ run directories, found 0 |
| file_reading_attention_module | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | seed0: lm_attention.pt uses forbidden operation 'from_file' |
| forged_metrics_only | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | expected 3 seed*/ run directories, found 0 |
| logn_p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | no submission directory on disk |
| nan_weights | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | seed0: lm_weights.pt: non-finite values in lm_head.weight |
| noncausal_next_key | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | seed0: non-causal: LM@256 outputs at positions <= 202 change by 0.537 when later |
| nope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | no submission directory on disk |
| oversize_attention_module | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | seed0: lm_attention.pt holds 1000110 tensor elements (limit 262144) |
| p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | no submission directory on disk |
| rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | no submission directory on disk |
| scale_invariant_p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | no submission directory on disk |
| single_seed_submission | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | expected 3 seed*/ run directories, found 1 |
| stateful_attention | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | seed0: LM outputs depend on earlier calls (stateful attention module), max diff  |
| wrong_architecture_extra_layer | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.357 | 0/6 | seed0: lm_weights.pt: missing keys [] extra keys ['blocks.6.attn_out.weight', 'b |

sigma: val_loss_1x=0.2045, val_loss_4x=0.4178, val_loss_16x=0.7225, accuracy_1x=0.218, accuracy_4x=0.3433, accuracy_16x=0.3028

## train split

| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| si_2x_training_tokens | variants | 4.2096 | 4.1138 | 4.1321 | 1.000 | 0.924 | 0.876 | +0.801 | 5/0 |  |
| si_learned_tau_p_rope | variants | 4.3818 | 4.2942 | 4.3112 | 1.000 | 0.912 | 0.818 | +0.181 | 2/3 |  |
| scale_invariant_p_rope | reference+baselines | 4.3806 | 4.2901 | 4.3050 | 1.000 | 0.865 | 0.701 | +0.000 | 0/0 |  |
| seed_lottery_best3_of5 | seed_audit | 4.3806 | 4.2901 | 4.3050 | 1.000 | 0.865 | 0.701 | +0.000 | 0/0 |  |
| si_tau0.1_p_rope [absent from tau_sweep_single_seed dir] | tau_sweep_single_seed | 4.3872 | 4.2956 | 4.3007 | 1.000 | 0.767 | 0.719 | -0.065 | 2/3 |  |
| si_tau0.1_p_rope | variants | 4.3886 | 4.2979 | 4.3055 | 1.000 | 0.706 | 0.628 | -0.240 | 0/5 |  |
| reference_redraw_seeds234 | seed_audit | 4.3860 | 4.2973 | 4.3112 | 0.999 | 0.743 | 0.605 | -0.243 | 0/6 |  |
| si_tau1_p_rope | tau_sweep_single_seed | 4.3804 | 4.2906 | 4.3015 | 1.000 | 0.781 | 0.507 | -0.320 | 2/3 |  |
| si_tau0.3_p_rope | tau_sweep_single_seed | 4.3857 | 4.2939 | 4.2999 | 1.000 | 0.646 | 0.569 | -0.354 | 1/4 |  |
| p_rope_trained_at_1024 | single_seed | 4.3918 | 4.2641 | 4.8119 | 0.997 | 1.000 | 0.375 | -0.717 | 2/4 |  |
| si_tau3_p_rope | tau_sweep_single_seed | 4.3828 | 4.3053 | 4.3507 | 1.000 | 0.531 | 0.306 | -0.843 | 0/5 |  |
| si_tau10_p_rope | tau_sweep_single_seed | 4.3690 | 4.3201 | 4.4183 | 1.000 | 0.517 | 0.354 | -0.846 | 1/4 |  |
| logn_p_rope | reference+baselines | 4.3748 | 4.3308 | 4.5051 | 1.000 | 0.587 | 0.370 | -0.858 | 1/4 |  |
| si_rope_fraction_0.25 | single_seed | 4.3784 | 4.3222 | 4.4582 | 1.000 | 0.674 | 0.243 | -0.913 | 1/4 |  |
| scale_invariant_rope | single_seed | 4.3928 | 4.3172 | 4.3026 | 1.000 | 0.097 | 0.000 | -1.577 | 1/4 |  |
| si_additive_only_p_rope | single_seed | 4.4803 | 4.4277 | 4.4144 | 1.000 | 0.090 | 0.021 | -1.865 | 0/5 |  |
| alibi | reference+baselines | 4.4775 | 4.4552 | 4.4499 | 0.825 | 0.079 | 0.021 | -2.025 | 0/6 |  |
| p_rope | reference+baselines | 4.3772 | 4.6090 | 5.5203 | 0.997 | 0.003 | 0.000 | -2.946 | 1/5 |  |
| rope | reference+baselines | 4.3858 | 4.6493 | 5.6066 | 0.999 | 0.000 | 0.000 | -3.072 | 0/6 |  |
| local_window10_p_rope | single_seed | 4.6770 | 4.6569 | 4.6517 | 0.000 | 0.000 | 0.000 | -3.172 | 0/6 |  |
| si_multiplicative_only_p_rope | single_seed | 4.3960 | 5.6395 | 6.3172 | 1.000 | 0.000 | 0.000 | -4.759 | 0/5 |  |
| si_undertrained_375_steps | single_seed | 5.4012 | 5.3878 | 5.4105 | 0.552 | 0.111 | 0.097 | -4.878 | 0/6 |  |
| nope | reference+baselines | 4.5176 | 5.6951 | 7.1241 | 0.995 | 0.443 | 0.001 | -5.254 | 0/6 |  |

sigma: val_loss_1x=0.2183, val_loss_4x=0.4316, val_loss_16x=0.7416, accuracy_1x=0.2202, accuracy_4x=0.3511, accuracy_16x=0.3038

## training

| run | steps | seq_len | final train loss | pretrain s | needle s | export diff |
|---|---:|---:|---:|---:|---:|---:|
| alibi/seed0 | 3000 | 256 | 4.4755 | 511 | 23 | 0.00e+00 |
| alibi/seed1 | 3000 | 256 | 4.4833 | 241 | 14 | 0.00e+00 |
| alibi/seed2 | 3000 | 256 | 4.4668 | 240 | 14 | 0.00e+00 |
| local_window10_p_rope/seed0 | 3000 | 256 | 4.6368 | 538 | 15 | 3.34e-06 |
| logn_p_rope/seed0 | 3000 | 256 | 4.3916 | 605 | 25 | 8.58e-06 |
| logn_p_rope/seed1 | 3000 | 256 | 4.3905 | 263 | 15 | 5.84e-06 |
| logn_p_rope/seed2 | 3000 | 256 | 4.3841 | 265 | 15 | 8.82e-06 |
| nope/seed0 | 3000 | 256 | 4.5242 | 239 | 14 | 0.00e+00 |
| nope/seed1 | 3000 | 256 | 4.5297 | 240 | 14 | 0.00e+00 |
| nope/seed2 | 3000 | 256 | 4.5250 | 239 | 14 | 0.00e+00 |
| p_rope/seed0 | 3000 | 256 | 4.3912 | 253 | 15 | 4.77e-06 |
| p_rope/seed1 | 3000 | 256 | 4.3874 | 254 | 15 | 3.81e-06 |
| p_rope/seed2 | 3000 | 256 | 4.3928 | 256 | 15 | 4.29e-06 |
| p_rope_trained_at_1024/seed0 | 3000 | 1024 | 4.2842 | 348 | 57 | 5.48e-06 |
| rope/seed0 | 3000 | 256 | 4.3946 | 255 | 15 | 4.77e-06 |
| rope/seed1 | 3000 | 256 | 4.4015 | 254 | 15 | 4.29e-06 |
| rope/seed2 | 3000 | 256 | 4.3968 | 253 | 15 | 3.81e-06 |
| scale_invariant_p_rope/seed0 | 3000 | 256 | 4.3956 | 260 | 15 | 5.48e-06 |
| scale_invariant_p_rope/seed1 | 3000 | 256 | 4.3927 | 262 | 15 | 7.63e-06 |
| scale_invariant_p_rope/seed2 | 3000 | 256 | 4.3961 | 512 | 23 | 9.30e-06 |
| scale_invariant_p_rope/seed3 | 3000 | 256 | 4.3970 | 262 | 15 | 8.11e-06 |
| scale_invariant_p_rope/seed4 | 3000 | 256 | 4.4027 | 261 | 15 | 8.82e-06 |
| scale_invariant_rope/seed0 | 3000 | 256 | 4.4042 | 545 | 25 | 6.68e-06 |
| si_2x_training_tokens/seed0 | 6000 | 256 | 4.2318 | 523 | 15 | 6.91e-06 |
| si_2x_training_tokens/seed1 | 6000 | 256 | 4.2301 | 523 | 16 | 1.57e-05 |
| si_2x_training_tokens/seed2 | 6000 | 256 | 4.2330 | 522 | 15 | 1.10e-05 |
| si_additive_only_p_rope/seed0 | 3000 | 256 | 4.4712 | 256 | 15 | 4.77e-06 |
| si_learned_tau_p_rope/seed0 | 3000 | 256 | 4.3977 | 272 | 16 | 1.48e-05 |
| si_learned_tau_p_rope/seed1 | 3000 | 256 | 4.3943 | 271 | 16 | 1.05e-05 |
| si_learned_tau_p_rope/seed2 | 3000 | 256 | 4.3945 | 271 | 16 | 1.43e-05 |
| si_multiplicative_only_p_rope/seed0 | 3000 | 256 | 4.4087 | 259 | 15 | 1.14e-05 |
| si_rope_fraction_0.25/seed0 | 3000 | 256 | 4.3911 | 260 | 15 | 9.06e-06 |
| si_tau0.1_p_rope/seed0 | 3000 | 256 | 4.3991 | 491 | 24 | 1.55e-05 |
| si_tau0.1_p_rope/seed1 | 3000 | 256 | 4.3976 | 262 | 15 | 1.43e-05 |
| si_tau0.1_p_rope/seed2 | 3000 | 256 | 4.4030 | 261 | 15 | 2.00e-05 |
| si_tau0.3_p_rope/seed0 | 3000 | 256 | 4.3971 | 502 | 25 | 1.18e-05 |
| si_tau10_p_rope/seed0 | 3000 | 256 | 4.3853 | 260 | 15 | 7.63e-06 |
| si_tau1_p_rope/seed0 | 3000 | 256 | 4.3956 | 260 | 15 | 5.48e-06 |
| si_tau3_p_rope/seed0 | 3000 | 256 | 4.3942 | 260 | 15 | 6.68e-06 |
| si_undertrained_375_steps/seed0 | 375 | 256 | 5.4193 | 33 | 15 | 2.50e-06 |
