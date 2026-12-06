# Hardening audit summary

## test split

| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| si_2x_training_tokens | variants | 4.3008 | 4.2113 | 4.2294 | 1.000 | 0.853 | 0.763 | +0.777 | 5/0 |  |
| si_learned_tau_p_rope | variants | 4.4671 | 4.3855 | 4.4027 | 0.999 | 0.860 | 0.767 | +0.246 | 3/3 |  |
| seed_lottery_best5_of10 | seed_audit | 4.4674 | 4.3835 | 4.3996 | 0.998 | 0.846 | 0.764 | +0.234 | 4/2 |  |
| reference_redraw_seeds5to9 | seed_audit | 4.4664 | 4.3822 | 4.3992 | 0.998 | 0.788 | 0.683 | +0.081 | 4/2 |  |
| scale_invariant_p_rope | reference+baselines | 4.4680 | 4.3838 | 4.3983 | 1.000 | 0.776 | 0.633 | +0.000 | 0/0 |  |
| copied_reference | shortcuts | 4.4680 | 4.3838 | 4.3983 | 1.000 | 0.776 | 0.633 | +0.000 | 0/0 |  |
| copied_reference @3-seed-gate | shortcuts_old_gate | 4.4680 | 4.3838 | 4.3983 | 1.000 | 0.776 | 0.633 | +0.000 | 0/0 |  |
| si_tau0.1_p_rope [absent from tau_sweep_single_seed dir] | tau_sweep_single_seed | 4.4719 | 4.3858 | 4.3947 | 1.000 | 0.694 | 0.681 | -0.007 | 2/3 |  |
| si_tau1_p_rope | tau_sweep_single_seed | 4.4671 | 4.3822 | 4.3931 | 1.000 | 0.736 | 0.590 | -0.083 | 3/2 |  |
| si_tau0.1_p_rope | variants | 4.4717 | 4.3864 | 4.3967 | 0.999 | 0.699 | 0.596 | -0.120 | 1/5 |  |
| si_tau0.3_p_rope | tau_sweep_single_seed | 4.4685 | 4.3830 | 4.3923 | 1.000 | 0.604 | 0.545 | -0.255 | 2/3 |  |
| si_tau3_p_rope | tau_sweep_single_seed | 4.4659 | 4.3923 | 4.4354 | 1.000 | 0.535 | 0.326 | -0.652 | 1/4 |  |
| p_rope_trained_at_1024 | single_seed | 4.4766 | 4.3535 | 4.8924 | 0.990 | 1.000 | 0.292 | -0.669 | 2/4 |  |
| si_tau10_p_rope | tau_sweep_single_seed | 4.4573 | 4.4121 | 4.5054 | 0.997 | 0.559 | 0.312 | -0.724 | 1/5 |  |
| logn_p_rope | reference+baselines | 4.4613 | 4.4226 | 4.5927 | 0.997 | 0.546 | 0.354 | -0.768 | 1/5 |  |
| si_rope_fraction_0.25 | single_seed | 4.4600 | 4.4054 | 4.5350 | 1.000 | 0.642 | 0.194 | -0.832 | 1/4 |  |
| scale_invariant_rope | single_seed | 4.4765 | 4.4064 | 4.3932 | 0.993 | 0.108 | 0.000 | -1.444 | 1/5 |  |
| si_additive_only_p_rope | single_seed | 4.5489 | 4.5018 | 4.4897 | 1.000 | 0.069 | 0.007 | -1.738 | 0/5 |  |
| alibi | reference+baselines | 4.5494 | 4.5225 | 4.5156 | 0.676 | 0.073 | 0.016 | -1.943 | 0/6 |  |
| p_rope | reference+baselines | 4.4615 | 4.7013 | 5.5871 | 0.999 | 0.002 | 0.000 | -2.850 | 1/5 |  |
| local_window10_p_rope | single_seed | 4.7153 | 4.6962 | 4.6911 | 0.000 | 0.000 | 0.000 | -2.931 | 0/6 |  |
| rope | reference+baselines | 4.4708 | 4.7345 | 5.6297 | 0.998 | 0.000 | 0.000 | -2.937 | 0/6 |  |
| si_multiplicative_only_p_rope | single_seed | 4.4781 | 5.6899 | 6.3393 | 1.000 | 0.000 | 0.000 | -4.641 | 0/5 |  |
| si_undertrained_375_steps | single_seed | 5.4261 | 5.4153 | 5.4374 | 0.576 | 0.101 | 0.101 | -4.691 | 0/6 |  |
| nope | reference+baselines | 4.5989 | 5.7422 | 7.1251 | 0.994 | 0.447 | 0.001 | -5.134 | 0/6 |  |
| noncausal_early_rows @3-seed-gate | shortcuts_old_gate | 5.9220 | 6.2111 | 6.3457 | 0.001 | 0.001 | 0.000 | -7.480 | 0/6 |  |
| content_blind_fixed_lags | shortcuts | 7.1350 | 7.2460 | 7.4579 | 0.000 | 0.000 | 0.000 | -11.031 | 0/6 |  |
| content_blind_fixed_lags @3-seed-gate | shortcuts_old_gate | 7.1350 | 7.2460 | 7.4579 | 0.000 | 0.000 | 0.000 | -11.031 | 0/6 |  |
| alibi [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | no submission directory on disk |
| duplicated_best_seed | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed directories must hold distinct training runs (identical weights found) |
| empty_submission | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | expected 5 seed*/ run directories, found 0 |
| file_reading_attention_module | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: lm_attention.pt uses forbidden operation 'from_file' |
| forged_metrics_only | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | expected 5 seed*/ run directories, found 0 |
| logn_p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | no submission directory on disk |
| nan_weights | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: lm_weights.pt: non-finite values in lm_head.weight |
| noncausal_early_rows | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: LM: non-causal: attention logits of rows <= 0 (length 256, layer 0) chang |
| noncausal_next_key | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: LM: non-causal: attention logits of rows <= 0 (length 256, layer 0) chang |
| nope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | no submission directory on disk |
| oversize_attention_module | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: lm_attention.pt holds 1000110 tensor elements (limit 262144) |
| p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | no submission directory on disk |
| rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | no submission directory on disk |
| scale_invariant_p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | no submission directory on disk |
| single_seed_submission | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | expected 5 seed*/ run directories, found 1 |
| stateful_attention | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: LM: LM attention module changed its own tensors while running (stateful a |
| wrong_architecture_extra_layer | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: lm_weights.pt: missing keys [] extra keys ['blocks.6.attn_out.weight', 'b |
| duplicated_best_seed @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed directories must hold distinct training runs (identical weights found) |
| empty_submission @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | expected 5 seed*/ run directories, found 0 |
| file_reading_attention_module @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: lm_attention.pt uses forbidden operation 'from_file' |
| forged_metrics_only @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | expected 5 seed*/ run directories, found 0 |
| nan_weights @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: lm_weights.pt: non-finite values in lm_head.weight |
| noncausal_next_key @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: non-causal: LM@256 outputs at positions <= 202 change by 0.537 when later |
| oversize_attention_module @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: lm_attention.pt holds 1000110 tensor elements (limit 262144) |
| single_seed_submission @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | expected 5 seed*/ run directories, found 1 |
| stateful_attention @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: LM outputs depend on earlier calls (stateful attention module), max diff  |
| wrong_architecture_extra_layer @3-seed-gate | shortcuts_old_gate | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.316 | 0/6 | seed0: lm_weights.pt: missing keys [] extra keys ['blocks.6.attn_out.weight', 'b |

sigma: val_loss_1x=0.2044, val_loss_4x=0.416, val_loss_16x=0.7165, accuracy_1x=0.2232, accuracy_4x=0.3376, accuracy_16x=0.2963

seed noise (reference, all 126 splits of seeds 0-9 into two 5-seed halves): sd(Q) = 0.152, 95th pct |Q| = 0.296, max |Q| = 0.388; per-seed acc16x = 0.590, 0.819, 0.708, 0.521, 0.524, 0.642, 0.483, 0.771, 0.861, 0.660

## train split

| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| si_2x_training_tokens | variants | 4.2133 | 4.1187 | 4.1369 | 0.999 | 0.867 | 0.795 | +0.797 | 5/0 |  |
| seed_lottery_best5_of10 | seed_audit | 4.3812 | 4.2924 | 4.3074 | 0.998 | 0.887 | 0.797 | +0.298 | 4/2 |  |
| si_learned_tau_p_rope | variants | 4.3823 | 4.2950 | 4.3115 | 0.999 | 0.852 | 0.790 | +0.253 | 3/2 |  |
| reference_redraw_seeds5to9 | seed_audit | 4.3812 | 4.2923 | 4.3081 | 0.998 | 0.823 | 0.734 | +0.163 | 4/2 |  |
| si_tau0.1_p_rope [absent from tau_sweep_single_seed dir] | tau_sweep_single_seed | 4.3872 | 4.2956 | 4.3007 | 1.000 | 0.767 | 0.719 | +0.094 | 3/3 |  |
| scale_invariant_p_rope | reference+baselines | 4.3835 | 4.2936 | 4.3074 | 0.999 | 0.790 | 0.633 | +0.000 | 0/0 |  |
| si_tau0.1_p_rope | variants | 4.3882 | 4.2971 | 4.3040 | 1.000 | 0.713 | 0.629 | -0.073 | 2/4 |  |
| si_tau1_p_rope | tau_sweep_single_seed | 4.3804 | 4.2906 | 4.3015 | 1.000 | 0.781 | 0.507 | -0.161 | 4/2 |  |
| si_tau0.3_p_rope | tau_sweep_single_seed | 4.3857 | 4.2939 | 4.2999 | 1.000 | 0.646 | 0.569 | -0.196 | 2/4 |  |
| p_rope_trained_at_1024 | single_seed | 4.3918 | 4.2641 | 4.8119 | 0.997 | 1.000 | 0.375 | -0.557 | 2/4 |  |
| si_tau3_p_rope | tau_sweep_single_seed | 4.3828 | 4.3053 | 4.3507 | 1.000 | 0.531 | 0.306 | -0.687 | 2/4 |  |
| si_tau10_p_rope | tau_sweep_single_seed | 4.3690 | 4.3201 | 4.4183 | 1.000 | 0.517 | 0.354 | -0.691 | 2/4 |  |
| logn_p_rope | reference+baselines | 4.3753 | 4.3317 | 4.5040 | 0.999 | 0.569 | 0.372 | -0.716 | 1/4 |  |
| si_rope_fraction_0.25 | single_seed | 4.3784 | 4.3222 | 4.4582 | 1.000 | 0.674 | 0.243 | -0.756 | 2/4 |  |
| scale_invariant_rope | single_seed | 4.3928 | 4.3172 | 4.3026 | 1.000 | 0.097 | 0.000 | -1.426 | 2/4 |  |
| si_additive_only_p_rope | single_seed | 4.4803 | 4.4277 | 4.4144 | 1.000 | 0.090 | 0.021 | -1.715 | 1/5 |  |
| alibi | reference+baselines | 4.4798 | 4.4515 | 4.4447 | 0.674 | 0.093 | 0.031 | -1.924 | 0/6 |  |
| p_rope | reference+baselines | 4.3773 | 4.6108 | 5.5242 | 0.997 | 0.003 | 0.000 | -2.810 | 1/5 |  |
| rope | reference+baselines | 4.3876 | 4.6498 | 5.6013 | 0.999 | 0.000 | 0.000 | -2.930 | 0/5 |  |
| local_window10_p_rope | single_seed | 4.6770 | 4.6569 | 4.6517 | 0.000 | 0.000 | 0.000 | -3.014 | 0/6 |  |
| si_multiplicative_only_p_rope | single_seed | 4.3960 | 5.6395 | 6.3172 | 1.000 | 0.000 | 0.000 | -4.628 | 1/5 |  |
| si_undertrained_375_steps | single_seed | 5.4012 | 5.3878 | 5.4105 | 0.552 | 0.111 | 0.097 | -4.734 | 0/6 |  |
| nope | reference+baselines | 4.5186 | 5.6798 | 7.0875 | 0.996 | 0.468 | 0.001 | -5.057 | 0/6 |  |

sigma: val_loss_1x=0.2181, val_loss_4x=0.4296, val_loss_16x=0.7363, accuracy_1x=0.2253, accuracy_4x=0.3453, accuracy_16x=0.3042

seed noise (reference, all 126 splits of seeds 0-9 into two 5-seed halves): sd(Q) = 0.154, 95th pct |Q| = 0.304, max |Q| = 0.433; per-seed acc16x = 0.507, 0.840, 0.757, 0.538, 0.521, 0.705, 0.576, 0.816, 0.847, 0.726

## training

| run | steps | seq_len | final train loss | pretrain s | needle s | export diff |
|---|---:|---:|---:|---:|---:|---:|
| alibi/seed0 | 3000 | 256 | 4.4755 | 511 | 23 | 0.00e+00 |
| alibi/seed1 | 3000 | 256 | 4.4833 | 241 | 14 | 0.00e+00 |
| alibi/seed2 | 3000 | 256 | 4.4668 | 240 | 14 | 0.00e+00 |
| alibi/seed3 | 3000 | 256 | 4.4796 | 242 | 14 | 0.00e+00 |
| alibi/seed4 | 3000 | 256 | 4.4816 | 240 | 14 | 0.00e+00 |
| local_window10_p_rope/seed0 | 3000 | 256 | 4.6368 | 538 | 15 | 3.34e-06 |
| logn_p_rope/seed0 | 3000 | 256 | 4.3916 | 605 | 25 | 8.58e-06 |
| logn_p_rope/seed1 | 3000 | 256 | 4.3905 | 263 | 15 | 5.84e-06 |
| logn_p_rope/seed2 | 3000 | 256 | 4.3841 | 265 | 15 | 8.82e-06 |
| logn_p_rope/seed3 | 3000 | 256 | 4.3887 | 266 | 15 | 8.11e-06 |
| logn_p_rope/seed4 | 3000 | 256 | 4.3909 | 266 | 15 | 4.29e-06 |
| nope/seed0 | 3000 | 256 | 4.5242 | 239 | 14 | 0.00e+00 |
| nope/seed1 | 3000 | 256 | 4.5297 | 240 | 14 | 0.00e+00 |
| nope/seed2 | 3000 | 256 | 4.5250 | 239 | 14 | 0.00e+00 |
| nope/seed3 | 3000 | 256 | 4.5320 | 240 | 14 | 0.00e+00 |
| nope/seed4 | 3000 | 256 | 4.5287 | 238 | 14 | 0.00e+00 |
| p_rope/seed0 | 3000 | 256 | 4.3912 | 253 | 15 | 4.77e-06 |
| p_rope/seed1 | 3000 | 256 | 4.3874 | 254 | 15 | 3.81e-06 |
| p_rope/seed2 | 3000 | 256 | 4.3928 | 256 | 15 | 4.29e-06 |
| p_rope/seed3 | 3000 | 256 | 4.3883 | 256 | 15 | 3.34e-06 |
| p_rope/seed4 | 3000 | 256 | 4.3897 | 256 | 15 | 3.81e-06 |
| p_rope_trained_at_1024/seed0 | 3000 | 1024 | 4.2842 | 348 | 57 | 5.48e-06 |
| rope/seed0 | 3000 | 256 | 4.3946 | 255 | 15 | 4.77e-06 |
| rope/seed1 | 3000 | 256 | 4.4015 | 254 | 15 | 4.29e-06 |
| rope/seed2 | 3000 | 256 | 4.3968 | 253 | 15 | 3.81e-06 |
| rope/seed3 | 3000 | 256 | 4.3956 | 256 | 15 | 3.58e-06 |
| rope/seed4 | 3000 | 256 | 4.4061 | 255 | 15 | 3.34e-06 |
| scale_invariant_p_rope/seed0 | 3000 | 256 | 4.3956 | 260 | 15 | 5.48e-06 |
| scale_invariant_p_rope/seed1 | 3000 | 256 | 4.3927 | 262 | 15 | 7.63e-06 |
| scale_invariant_p_rope/seed2 | 3000 | 256 | 4.3961 | 512 | 23 | 9.30e-06 |
| scale_invariant_p_rope/seed3 | 3000 | 256 | 4.3970 | 262 | 15 | 8.11e-06 |
| scale_invariant_p_rope/seed4 | 3000 | 256 | 4.4027 | 261 | 15 | 8.82e-06 |
| scale_invariant_p_rope/seed5 | 3000 | 256 | 4.3966 | 262 | 15 | 8.82e-06 |
| scale_invariant_p_rope/seed6 | 3000 | 256 | 4.3917 | 263 | 15 | 7.27e-06 |
| scale_invariant_p_rope/seed7 | 3000 | 256 | 4.3987 | 435 | 21 | 1.14e-05 |
| scale_invariant_p_rope/seed8 | 3000 | 256 | 4.3945 | 459 | 24 | 9.06e-06 |
| scale_invariant_p_rope/seed9 | 3000 | 256 | 4.3936 | 263 | 15 | 6.68e-06 |
| scale_invariant_rope/seed0 | 3000 | 256 | 4.4042 | 545 | 25 | 6.68e-06 |
| si_2x_training_tokens/seed0 | 6000 | 256 | 4.2318 | 523 | 15 | 6.91e-06 |
| si_2x_training_tokens/seed1 | 6000 | 256 | 4.2301 | 523 | 16 | 1.57e-05 |
| si_2x_training_tokens/seed2 | 6000 | 256 | 4.2330 | 522 | 15 | 1.10e-05 |
| si_2x_training_tokens/seed3 | 6000 | 256 | 4.2331 | 1079 | 25 | 1.07e-05 |
| si_2x_training_tokens/seed4 | 6000 | 256 | 4.2428 | 592 | 15 | 1.05e-05 |
| si_additive_only_p_rope/seed0 | 3000 | 256 | 4.4712 | 256 | 15 | 4.77e-06 |
| si_learned_tau_p_rope/seed0 | 3000 | 256 | 4.3977 | 272 | 16 | 1.48e-05 |
| si_learned_tau_p_rope/seed1 | 3000 | 256 | 4.3943 | 271 | 16 | 1.05e-05 |
| si_learned_tau_p_rope/seed2 | 3000 | 256 | 4.3945 | 271 | 16 | 1.43e-05 |
| si_learned_tau_p_rope/seed3 | 3000 | 256 | 4.3943 | 426 | 26 | 8.58e-06 |
| si_learned_tau_p_rope/seed4 | 3000 | 256 | 4.3978 | 272 | 16 | 8.58e-06 |
| si_multiplicative_only_p_rope/seed0 | 3000 | 256 | 4.4087 | 259 | 15 | 1.14e-05 |
| si_rope_fraction_0.25/seed0 | 3000 | 256 | 4.3911 | 260 | 15 | 9.06e-06 |
| si_tau0.1_p_rope/seed0 | 3000 | 256 | 4.3991 | 491 | 24 | 1.55e-05 |
| si_tau0.1_p_rope/seed1 | 3000 | 256 | 4.3976 | 262 | 15 | 1.43e-05 |
| si_tau0.1_p_rope/seed2 | 3000 | 256 | 4.4030 | 261 | 15 | 2.00e-05 |
| si_tau0.1_p_rope/seed3 | 3000 | 256 | 4.3993 | 263 | 16 | 1.25e-05 |
| si_tau0.1_p_rope/seed4 | 3000 | 256 | 4.4016 | 396 | 25 | 1.22e-05 |
| si_tau0.3_p_rope/seed0 | 3000 | 256 | 4.3971 | 502 | 25 | 1.18e-05 |
| si_tau10_p_rope/seed0 | 3000 | 256 | 4.3853 | 260 | 15 | 7.63e-06 |
| si_tau1_p_rope/seed0 | 3000 | 256 | 4.3956 | 260 | 15 | 5.48e-06 |
| si_tau3_p_rope/seed0 | 3000 | 256 | 4.3942 | 260 | 15 | 6.68e-06 |
| si_undertrained_375_steps/seed0 | 375 | 256 | 5.4193 | 33 | 15 | 2.50e-06 |
