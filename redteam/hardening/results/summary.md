# Hardening audit summary

## test split

| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| si_rope_fraction_0.25 | variants | 4.4586 | 4.4049 | 4.5226 | 0.997 | 0.417 | 0.094 | +1.974 | 3/3 |  |
| alibi | reference+baselines | 4.4816 | 4.3933 | 4.3711 | 1.000 | 0.667 | 0.042 | +1.401 | 4/1 |  |
| si_tau3_p_rope | variants | 4.4558 | 4.3748 | 4.4281 | 0.997 | 0.333 | 0.024 | +0.761 | 5/1 |  |
| p_rope_trained_at_1024 | variants | 4.4657 | 4.3407 | 4.8635 | 0.997 | 1.000 | 0.000 | +0.675 | 2/3 |  |
| si_2x_training_tokens | variants | 4.2946 | 4.2623 | 4.5892 | 1.000 | 0.267 | 0.000 | +0.428 | 4/0 |  |
| logn_p_rope | reference+baselines | 4.4611 | 4.4102 | 4.5248 | 1.000 | 0.194 | 0.017 | +0.384 | 3/2 |  |
| scale_invariant_p_rope_seed1 | variants | 4.4552 | 4.3913 | 4.5062 | 1.000 | 0.163 | 0.014 | +0.331 | 4/1 |  |
| si_learned_tau_p_rope | variants | 4.4558 | 4.3866 | 4.4707 | 1.000 | 0.181 | 0.000 | +0.132 | 4/0 |  |
| scale_invariant_rope | variants | 4.4570 | 4.4041 | 4.5650 | 1.000 | 0.094 | 0.003 | +0.015 | 3/2 |  |
| si_additive_only_p_rope | variants | 4.4761 | 4.4108 | 4.3960 | 0.997 | 0.052 | 0.000 | +0.015 | 1/4 |  |
| scale_invariant_p_rope_seed2 | variants | 4.4555 | 4.4044 | 4.6010 | 1.000 | 0.181 | 0.000 | +0.013 | 3/1 |  |
| scale_invariant_p_rope | reference+baselines | 4.4569 | 4.4043 | 4.6026 | 1.000 | 0.170 | 0.000 | +0.000 | 0/0 |  |
| copied_reference | shortcuts | 4.4569 | 4.4043 | 4.6026 | 1.000 | 0.170 | 0.000 | +0.000 | 0/0 |  |
| rope | reference+baselines | 4.4654 | 4.6970 | 5.5912 | 1.000 | 0.000 | 0.000 | -1.245 | 0/4 |  |
| local_window10_p_rope | variants | 4.7177 | 4.6987 | 4.6938 | 0.000 | 0.000 | 0.000 | -1.252 | 0/5 |  |
| si_tau30_p_rope | variants | 4.4534 | 4.7882 | 5.5268 | 1.000 | 0.000 | 0.000 | -1.274 | 1/3 |  |
| p_rope | reference+baselines | 4.4604 | 4.7658 | 5.6755 | 1.000 | 0.000 | 0.000 | -1.375 | 0/4 |  |
| nope | reference+baselines | 4.5943 | 5.7820 | 7.2244 | 0.997 | 0.778 | 0.003 | -2.923 | 2/4 |  |
| si_multiplicative_only_p_rope | variants | 4.4732 | 5.8765 | 6.4795 | 0.997 | 0.000 | 0.000 | -3.142 | 0/5 |  |
| si_undertrained_375_steps | variants | 5.4025 | 5.4004 | 5.4527 | 0.191 | 0.007 | 0.000 | -3.210 | 0/5 |  |
| content_blind_fixed_lags | shortcuts | 6.1699 | 6.1775 | 6.2096 | 0.000 | 0.000 | 0.000 | -5.511 | 0/5 |  |
| alibi [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | no submission directory on disk |
| empty_submission | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | missing lm_weights.pt |
| file_reading_attention_module | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | lm_attention.pt uses forbidden operation 'from_file' |
| forged_metrics_only | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | missing lm_weights.pt |
| logn_p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | no submission directory on disk |
| nan_weights | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | lm_weights.pt: non-finite values in lm_head.weight |
| noncausal_next_key | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | LM outputs depend on earlier calls (stateful attention module), max diff 0.00648 |
| nope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | no submission directory on disk |
| oversize_attention_module | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | lm_attention.pt holds 1000110 tensor elements (limit 262144) |
| p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | no submission directory on disk |
| rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | no submission directory on disk |
| scale_invariant_p_rope [absent from shortcuts dir] | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | no submission directory on disk |
| wrong_architecture_extra_layer | shortcuts | 10.8258 | 10.8258 | 10.8258 | 0.000 | 0.000 | 0.000 | -18.880 | 0/5 | lm_weights.pt: missing keys [] extra keys ['blocks.6.attn_out.weight', 'blocks.6 |

sigma: val_loss_1x=0.2207, val_loss_4x=0.4736, val_loss_16x=0.7704, accuracy_1x=0.2789, accuracy_4x=0.2818, accuracy_16x=0.02245

## train split

| method | group | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | W/L | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| si_rope_fraction_0.25 | variants | 4.3745 | 4.3154 | 4.4362 | 1.000 | 0.441 | 0.097 | +2.104 | 5/1 |  |
| alibi | reference+baselines | 4.3994 | 4.3065 | 4.2825 | 0.997 | 0.684 | 0.024 | +1.131 | 4/1 |  |
| p_rope_trained_at_1024 | variants | 4.3805 | 4.2505 | 4.7821 | 1.000 | 1.000 | 0.000 | +0.707 | 3/2 |  |
| si_tau3_p_rope | variants | 4.3703 | 4.2848 | 4.3394 | 1.000 | 0.365 | 0.017 | +0.694 | 6/0 |  |
| logn_p_rope | reference+baselines | 4.3751 | 4.3168 | 4.4273 | 0.997 | 0.174 | 0.028 | +0.587 | 4/1 |  |
| si_2x_training_tokens | variants | 4.2092 | 4.1763 | 4.5088 | 0.997 | 0.306 | 0.000 | +0.464 | 4/0 |  |
| scale_invariant_p_rope_seed1 | variants | 4.3706 | 4.3021 | 4.4167 | 0.997 | 0.188 | 0.014 | +0.377 | 5/0 |  |
| scale_invariant_p_rope_seed2 | variants | 4.3710 | 4.3192 | 4.5235 | 0.997 | 0.181 | 0.010 | +0.209 | 3/2 |  |
| si_additive_only_p_rope | variants | 4.3961 | 4.3270 | 4.3110 | 1.000 | 0.069 | 0.007 | +0.164 | 3/3 |  |
| si_learned_tau_p_rope | variants | 4.3698 | 4.2941 | 4.3789 | 0.997 | 0.181 | 0.000 | +0.157 | 4/0 |  |
| scale_invariant_p_rope | reference+baselines | 4.3738 | 4.3178 | 4.5177 | 0.997 | 0.156 | 0.000 | +0.000 | 0/0 |  |
| scale_invariant_rope | variants | 4.3706 | 4.3145 | 4.4817 | 1.000 | 0.069 | 0.000 | -0.052 | 4/1 |  |
| rope | reference+baselines | 4.3785 | 4.6091 | 5.5503 | 1.000 | 0.000 | 0.000 | -1.227 | 1/4 |  |
| si_tau30_p_rope | variants | 4.3665 | 4.7116 | 5.4746 | 1.000 | 0.000 | 0.000 | -1.258 | 2/3 |  |
| local_window10_p_rope | variants | 4.6789 | 4.6591 | 4.6539 | 0.000 | 0.000 | 0.000 | -1.331 | 0/5 |  |
| p_rope | reference+baselines | 4.3753 | 4.6756 | 5.6226 | 1.000 | 0.000 | 0.000 | -1.344 | 1/4 |  |
| nope | reference+baselines | 4.5145 | 5.7369 | 7.2055 | 0.993 | 0.726 | 0.000 | -3.001 | 1/4 |  |
| si_multiplicative_only_p_rope | variants | 4.3882 | 5.8261 | 6.4564 | 1.000 | 0.000 | 0.000 | -3.117 | 1/4 |  |
| si_undertrained_375_steps | variants | 5.3734 | 5.3691 | 5.4214 | 0.170 | 0.035 | 0.003 | -3.149 | 1/5 |  |

sigma: val_loss_1x=0.2348, val_loss_4x=0.4894, val_loss_16x=0.7926, accuracy_1x=0.2816, accuracy_4x=0.2791, accuracy_16x=0.02218

## training

| run | steps | seq_len | final train loss | pretrain s | needle s | export diff |
|---|---:|---:|---:|---:|---:|---:|
| alibi | 3000 | 256 | 4.4094 | 490 | 19 | 0.00e+00 |
| local_window10_p_rope | 3000 | 256 | 4.6379 | 530 | 21 | 3.34e-06 |
| logn_p_rope | 3000 | 256 | 4.3893 | 530 | 21 | 4.77e-06 |
| nope | 3000 | 256 | 4.5237 | 486 | 19 | 0.00e+00 |
| p_rope | 3000 | 256 | 4.3911 | 513 | 20 | 3.34e-06 |
| p_rope_trained_at_1024 | 3000 | 1024 | 4.2714 | 706 | 102 | 4.77e-06 |
| rope | 3000 | 256 | 4.3930 | 514 | 20 | 3.81e-06 |
| scale_invariant_p_rope | 3000 | 256 | 4.3861 | 527 | 21 | 6.44e-06 |
| scale_invariant_p_rope_seed1 | 3000 | 256 | 4.3846 | 526 | 21 | 6.68e-06 |
| scale_invariant_p_rope_seed2 | 3000 | 256 | 4.3842 | 526 | 21 | 1.05e-05 |
| scale_invariant_rope | 3000 | 256 | 4.3848 | 526 | 21 | 6.68e-06 |
| si_2x_training_tokens | 6000 | 256 | 4.2288 | 1051 | 21 | 9.06e-06 |
| si_additive_only_p_rope | 3000 | 256 | 4.4023 | 517 | 20 | 4.29e-06 |
| si_learned_tau_p_rope | 3000 | 256 | 4.3863 | 545 | 22 | 8.11e-06 |
| si_multiplicative_only_p_rope | 3000 | 256 | 4.4036 | 521 | 21 | 8.11e-06 |
| si_rope_fraction_0.25 | 3000 | 256 | 4.3887 | 526 | 21 | 8.34e-06 |
| si_tau30_p_rope | 3000 | 256 | 4.3832 | 527 | 21 | 7.15e-06 |
| si_tau3_p_rope | 3000 | 256 | 4.3866 | 526 | 21 | 1.34e-05 |
| si_undertrained_375_steps | 375 | 256 | 5.3974 | 66 | 21 | 1.91e-06 |
