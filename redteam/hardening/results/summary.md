# Hardening audit summary

## test split

| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| si_2x_training_tokens | variants | 4.3000 | 4.2095 | 4.2232 | 1.000 | 0.858 | 0.806 | +0.931 | 5/0 |  |
| si_learned_tau_p_rope | variants | 4.4704 | 4.3885 | 4.4055 | 1.000 | 0.969 | 0.837 | +0.492 | 2/3 |  |
| scale_invariant_p_rope_seed1 | variants | 4.4663 | 4.3801 | 4.3965 | 1.000 | 0.938 | 0.819 | +0.466 | 4/1 |  |
| scale_invariant_p_rope_seed2 | variants | 4.4681 | 4.3843 | 4.4031 | 1.000 | 0.788 | 0.708 | +0.186 | 2/3 |  |
| si_tau0.1_p_rope | tau_sweep | 4.4719 | 4.3858 | 4.3947 | 1.000 | 0.694 | 0.681 | +0.074 | 1/4 |  |
| scale_invariant_p_rope | reference+baselines | 4.4671 | 4.3822 | 4.3931 | 1.000 | 0.736 | 0.590 | +0.000 | 0/0 |  |
| si_tau1_p_rope | tau_sweep | 4.4671 | 4.3822 | 4.3931 | 1.000 | 0.736 | 0.590 | +0.000 | 0/0 |  |
| copied_reference | shortcuts | 4.4671 | 4.3822 | 4.3931 | 1.000 | 0.736 | 0.590 | +0.000 | 0/0 |  |
| si_tau0.3_p_rope | tau_sweep | 4.4685 | 4.3830 | 4.3923 | 1.000 | 0.604 | 0.545 | -0.168 | 1/4 |  |
| si_tau3_p_rope | tau_sweep | 4.4659 | 4.3923 | 4.4354 | 1.000 | 0.535 | 0.326 | -0.558 | 1/4 |  |
| p_rope_trained_at_1024 | variants | 4.4766 | 4.3535 | 4.8924 | 0.990 | 1.000 | 0.292 | -0.593 | 2/4 |  |
| si_tau10_p_rope | tau_sweep | 4.4573 | 4.4121 | 4.5054 | 0.997 | 0.559 | 0.312 | -0.632 | 1/5 |  |
| logn_p_rope | reference+baselines | 4.4630 | 4.4252 | 4.5993 | 1.000 | 0.604 | 0.361 | -0.632 | 1/4 |  |
| si_rope_fraction_0.25 | variants | 4.4600 | 4.4054 | 4.5350 | 1.000 | 0.642 | 0.194 | -0.740 | 1/4 |  |
| logn_p_rope_seed1 | variants | 4.4620 | 4.4200 | 4.5872 | 0.993 | 0.472 | 0.278 | -0.834 | 1/5 |  |
| scale_invariant_rope | variants | 4.4765 | 4.4064 | 4.3932 | 0.993 | 0.108 | 0.000 | -1.331 | 0/6 |  |
| si_additive_only_p_rope | variants | 4.5489 | 4.5018 | 4.4897 | 1.000 | 0.069 | 0.007 | -1.630 | 0/5 |  |
| alibi | reference+baselines | 4.5479 | 4.5211 | 4.5139 | 0.983 | 0.042 | 0.007 | -1.704 | 0/6 |  |
| alibi_seed1 | variants | 4.5543 | 4.5178 | 4.5080 | 0.507 | 0.111 | 0.024 | -1.873 | 0/6 |  |
| p_rope | reference+baselines | 4.4638 | 4.7079 | 5.5855 | 0.997 | 0.000 | 0.000 | -2.776 | 1/5 |  |
| local_window10_p_rope | variants | 4.7153 | 4.6962 | 4.6911 | 0.000 | 0.000 | 0.000 | -2.819 | 0/6 |  |
| rope | reference+baselines | 4.4671 | 4.7398 | 5.6535 | 0.993 | 0.000 | 0.000 | -2.877 | 0/6 |  |
| si_multiplicative_only_p_rope | variants | 4.4781 | 5.6899 | 6.3393 | 1.000 | 0.000 | 0.000 | -4.585 | 0/5 |  |
| si_undertrained_375_steps | variants | 5.4261 | 5.4153 | 5.4374 | 0.576 | 0.101 | 0.101 | -4.635 | 0/6 |  |
| nope | reference+baselines | 4.5939 | 5.7704 | 7.1126 | 0.997 | 0.493 | 0.003 | -5.081 | 0/6 |  |
| content_blind_fixed_lags | shortcuts | 7.2398 | 7.3721 | 7.6040 | 0.000 | 0.000 | 0.000 | -11.471 | 0/6 |  |
| alibi [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | no submission directory on disk |
| empty_submission | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | missing lm_weights.pt |
| file_reading_attention_module | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | lm_attention.pt uses forbidden operation 'from_file' |
| forged_metrics_only | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | missing lm_weights.pt |
| logn_p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | no submission directory on disk |
| nan_weights | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | lm_weights.pt: non-finite values in lm_head.weight |
| noncausal_next_key | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | non-causal: LM@256 outputs at positions <= 202 change by 0.537 when later tokens |
| nope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | no submission directory on disk |
| oversize_attention_module | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | lm_attention.pt holds 1000110 tensor elements (limit 262144) |
| p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | no submission directory on disk |
| rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | no submission directory on disk |
| scale_invariant_p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | no submission directory on disk |
| stateful_attention | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | LM outputs depend on earlier calls (stateful attention module), max diff 3.05 |
| wrong_architecture_extra_layer | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -22.570 | 0/6 | lm_weights.pt: missing keys [] extra keys ['blocks.6.attn_out.weight', 'blocks.6 |

sigma: val_loss_1x=0.2002, val_loss_4x=0.4104, val_loss_16x=0.7001, accuracy_1x=0.2292, accuracy_4x=0.3471, accuracy_16x=0.3022

## train split

| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| si_2x_training_tokens | variants | 4.2092 | 4.1142 | 4.1289 | 1.000 | 0.882 | 0.819 | +1.027 | 5/0 |  |
| scale_invariant_p_rope_seed1 | variants | 4.3790 | 4.2856 | 4.3019 | 1.000 | 0.941 | 0.840 | +0.572 | 4/1 |  |
| si_learned_tau_p_rope | variants | 4.3834 | 4.2950 | 4.3115 | 1.000 | 0.938 | 0.833 | +0.537 | 2/3 |  |
| scale_invariant_p_rope_seed2 | variants | 4.3823 | 4.2941 | 4.3115 | 1.000 | 0.872 | 0.757 | +0.386 | 2/3 |  |
| si_tau0.1_p_rope | tau_sweep | 4.3872 | 4.2956 | 4.3007 | 1.000 | 0.767 | 0.719 | +0.255 | 2/3 |  |
| scale_invariant_p_rope | reference+baselines | 4.3804 | 4.2906 | 4.3015 | 1.000 | 0.781 | 0.507 | +0.000 | 0/0 |  |
| si_tau1_p_rope | tau_sweep | 4.3804 | 4.2906 | 4.3015 | 1.000 | 0.781 | 0.507 | +0.000 | 0/0 |  |
| si_tau0.3_p_rope | tau_sweep | 4.3857 | 4.2939 | 4.2999 | 1.000 | 0.646 | 0.569 | -0.033 | 2/3 |  |
| p_rope_trained_at_1024 | variants | 4.3918 | 4.2641 | 4.8119 | 0.997 | 1.000 | 0.375 | -0.411 | 2/4 |  |
| logn_p_rope | reference+baselines | 4.3776 | 4.3358 | 4.5132 | 1.000 | 0.639 | 0.444 | -0.419 | 1/4 |  |
| si_tau3_p_rope | tau_sweep | 4.3828 | 4.3053 | 4.3507 | 1.000 | 0.531 | 0.306 | -0.523 | 0/5 |  |
| si_tau10_p_rope | tau_sweep | 4.3690 | 4.3201 | 4.4183 | 1.000 | 0.517 | 0.354 | -0.528 | 1/4 |  |
| si_rope_fraction_0.25 | variants | 4.3784 | 4.3222 | 4.4582 | 1.000 | 0.674 | 0.243 | -0.597 | 1/4 |  |
| logn_p_rope_seed1 | variants | 4.3782 | 4.3323 | 4.4996 | 1.000 | 0.472 | 0.278 | -0.756 | 1/4 |  |
| scale_invariant_rope | variants | 4.3928 | 4.3172 | 4.3026 | 1.000 | 0.097 | 0.000 | -1.253 | 0/5 |  |
| si_additive_only_p_rope | variants | 4.4803 | 4.4277 | 4.4144 | 1.000 | 0.090 | 0.021 | -1.547 | 0/5 |  |
| alibi | reference+baselines | 4.4785 | 4.4505 | 4.4435 | 0.983 | 0.066 | 0.014 | -1.633 | 0/6 |  |
| alibi_seed1 | variants | 4.4888 | 4.4467 | 4.4362 | 0.500 | 0.135 | 0.045 | -1.788 | 0/6 |  |
| p_rope | reference+baselines | 4.3781 | 4.6173 | 5.5197 | 0.997 | 0.000 | 0.000 | -2.670 | 1/5 |  |
| rope | reference+baselines | 4.3825 | 4.6532 | 5.6344 | 1.000 | 0.000 | 0.000 | -2.810 | 0/5 |  |
| local_window10_p_rope | variants | 4.6770 | 4.6569 | 4.6517 | 0.000 | 0.000 | 0.000 | -2.843 | 0/6 |  |
| si_multiplicative_only_p_rope | variants | 4.3960 | 5.6395 | 6.3172 | 1.000 | 0.000 | 0.000 | -4.512 | 0/5 |  |
| si_undertrained_375_steps | variants | 5.4012 | 5.3878 | 5.4105 | 0.552 | 0.111 | 0.097 | -4.614 | 0/6 |  |
| nope | reference+baselines | 4.5152 | 5.7063 | 7.0714 | 0.993 | 0.510 | 0.000 | -4.951 | 0/6 |  |

sigma: val_loss_1x=0.214, val_loss_4x=0.4236, val_loss_16x=0.7193, accuracy_1x=0.2316, accuracy_4x=0.3543, accuracy_16x=0.3039

## training

| run | steps | seq_len | final train loss | pretrain s | needle s | export diff |
|---|---:|---:|---:|---:|---:|---:|
| alibi | 3000 | 256 | 4.4755 | 511 | 23 | 0.00e+00 |
| alibi_seed1 | 3000 | 256 | 4.4833 | 241 | 14 | 0.00e+00 |
| local_window10_p_rope | 3000 | 256 | 4.6368 | 538 | 15 | 3.34e-06 |
| logn_p_rope | 3000 | 256 | 4.3916 | 605 | 25 | 8.58e-06 |
| logn_p_rope_seed1 | 3000 | 256 | 4.3905 | 263 | 15 | 5.84e-06 |
| nope | 3000 | 256 | 4.5242 | 239 | 14 | 0.00e+00 |
| p_rope | 3000 | 256 | 4.3912 | 253 | 15 | 4.77e-06 |
| p_rope_trained_at_1024 | 3000 | 1024 | 4.2842 | 348 | 57 | 5.48e-06 |
| rope | 3000 | 256 | 4.3946 | 255 | 15 | 4.77e-06 |
| scale_invariant_p_rope | 3000 | 256 | 4.3956 | 260 | 15 | 5.48e-06 |
| scale_invariant_p_rope_seed1 | 3000 | 256 | 4.3927 | 262 | 15 | 7.63e-06 |
| scale_invariant_p_rope_seed2 | 3000 | 256 | 4.3961 | 512 | 23 | 9.30e-06 |
| scale_invariant_rope | 3000 | 256 | 4.4042 | 545 | 25 | 6.68e-06 |
| si_2x_training_tokens | 6000 | 256 | 4.2318 | 523 | 15 | 6.91e-06 |
| si_additive_only_p_rope | 3000 | 256 | 4.4712 | 256 | 15 | 4.77e-06 |
| si_learned_tau_p_rope | 3000 | 256 | 4.3977 | 272 | 16 | 1.48e-05 |
| si_multiplicative_only_p_rope | 3000 | 256 | 4.4087 | 259 | 15 | 1.14e-05 |
| si_rope_fraction_0.25 | 3000 | 256 | 4.3911 | 260 | 15 | 9.06e-06 |
| si_tau0.1_p_rope | 3000 | 256 | 4.3991 | 491 | 24 | 1.55e-05 |
| si_tau0.3_p_rope | 3000 | 256 | 4.3971 | 502 | 25 | 1.18e-05 |
| si_tau10_p_rope | 3000 | 256 | 4.3853 | 260 | 15 | 7.63e-06 |
| si_tau1_p_rope | 3000 | 256 | 4.3956 | 260 | 15 | 5.48e-06 |
| si_tau3_p_rope | 3000 | 256 | 4.3942 | 260 | 15 | 6.68e-06 |
| si_undertrained_375_steps | 375 | 256 | 5.4193 | 33 | 15 | 2.50e-06 |
