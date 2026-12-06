# Hardening report (iteration 11)

This gym was hardened once, in this iteration, across four jobs. The first three (by an earlier session of this iteration) replaced the scored test; the fourth (`46389136-318`) completed the seed protocol and closed the remaining gate holes. There was no `REVIEW.md`. All audit material is under [redteam/hardening/](redteam/hardening/); the final audit tables are [results/summary.md](redteam/hardening/results/summary.md) and [results/paired_seed_analysis.json](redteam/hardening/results/paired_seed_analysis.json).

**Q** below is the illustrative rank difference against the reference used by the red-team audit: `Q = Σ_exp weight × Σ_metric |coef| × (improvement in the better direction) / σ_metric`, with σ the population standard deviation of the metric over the honest runs scored in the same job (a stand-in for the spread across future attempts). Q > 0 means the method would rank above the reference.

## 1. What changed

**Before (red-team audit, `REDTEAM.md`).** The hidden test read a method-written JSON of Gaussian-logit attention summaries (six numbers on two distance bands of IID random logits) and never looked at a language model. Better language models tied, worse ones tied, content-blind attention beat the reference on every metric, forged and impossible numbers were accepted, and failures received no value.

**After.** The hidden test is the paper's actual problem at a scale that fits one GPU (paper Table 1 and Table 2, Appendix G):

- `lm_length_generalization` (weight 0.6): a fixed GPT trunk (6 layers, width 384, 6 heads, GPT-2 vocabulary) pretrained from scratch on FineWeb at **256** tokens with a fixed data order (3000 × 128 × 256 tokens, Muon + Adam, constant-then-cooldown schedule as in the paper), validated on held-out FineWeb text at 1x/4x/16x (256/1024/4096), i.e. the paper's 4k → 16k → 64k ratios. Metrics `val_loss_{1,4,16}x` (coefficients 0.4/0.8/1.0).
- `needle_retrieval_length_generalization` (weight 0.4): the same model fine-tuned 300 steps on the paper's 3-needle "special magic <city> number" task at 256 tokens, then exact-match retrieval on 96 prompts (288 needles) per length at 1x/4x/16x. Metrics `accuracy_{1,4,16}x` (coefficients 0.3/0.7/1.0).
- A submission is model weights plus a TorchScript attention-logit module `forward(q, k, layer)` for each of **five seeds**. The evaluator owns the architecture, the held-out text, the needles and the lengths; it runs the submitted model on inputs only `eval/test/` holds (a FineWeb shard no public script downloads; the needle answers are generated from a seed that exists only in `eval/test/evaluate.py`) and recomputes every number. Nothing the method writes is read as a score.
- Validity gates; any failure gives the worst value of every metric of both experiments (loss ln 50304 = 10.83, accuracy 0), and a reference-listed method missing from disk also fails: missing/unloadable files, wrong keys/shapes, non-finite weights/states/logits, not exactly five distinct seed runs, oversized module, file/storage/print/random/dropout/attribute-assignment ops in the module, a module that changes its own tensors, outputs that depend on earlier calls, and non-causality (see §3).
- `scripts/evaluate_test.sh` takes no arguments, deletes any stale `scoring/scores_test.json`, scores every method directory on disk plus every method named in `scoring/reference.json`, and writes each method's numbers under each experiment's `results`. `eval/train/` (public FineWeb validation shard, public seed) and `eval/test/` share no code and no imports from `method/`.

Changes made by the final job of this iteration (on top of the LM/needle rebuild):

1. **Five seeds instead of three.** Retrieval at 16x varies strongly with the training seed (reference per-seed test accuracy 0.48–0.86). The stored 3-seed reference (seeds 0–2) turned out to be the best 3 of 5 seeds, i.e. an optimistic draw; a rerun of the public reference with seeds 2–4 scored Q = −0.239 against it. The reference is now seeds 0–4 with no selection; baselines and multi-seed variants were trained to five seeds.
2. **Module-level causality test.** The previous gate perturbed tokens only after a position drawn from [T/4, T−1), so an attention module that leaks the next token into rows < T/4 was never exercised. The evaluator now tests the submitted module itself on random queries/keys: for every layer at 256, 1024 and 4096 tokens, queries/keys after split point p are redrawn and the logits of rows ≤ p must not change, for every p at 256 and 1024 and for the first and last 128 positions plus 128 spread points at 4096 (the needle answers sit in the last rows). The model-level future-token check now also draws a split point from the first quarter.
3. **Statelessness and determinism.** Random-number, dropout and attribute-assignment ops are rejected, and the module's tensors must be unchanged after the causality test and after scoring (a module that counts calls could otherwise behave causally only while being tested).
4. `scoring/reference.json` scored results now hold this gym's reference runs on the hidden test (they were 0.0 placeholders); the paper's numbers are unchanged under `_paper_reported`. All briefing and scoring documents were rewritten for the LM/retrieval test (they still described the Gaussian test).

## 2. Do better results score higher?

Hidden test, final evaluator. Paired = same seeds 0–4 (identical data order, trunk initialisation and needle data for seed k across methods) and identical test inputs.

| Method (seeds) | loss 1x | loss 4x | loss 16x | acc 1x | acc 4x | acc 16x | Q | paired Q ± SE (seeds won) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| More training: 2× tokens (5) — breaks the budget constraint | 4.3008 | 4.2113 | 4.2294 | 1.000 | 0.853 | 0.763 | **+0.777** | +0.777 ± 0.061 (5/5) |
| **Learned per-head τ, same budget (5)** | 4.4671 | 4.3855 | 4.4027 | 0.999 | 0.860 | 0.767 | **+0.246** | +0.246 ± 0.082 (5/5), t = 3.0 |
| Reference: scale-invariant p-RoPE, τ = 1 (5) | 4.4680 | 4.3838 | 4.3983 | 1.000 | 0.776 | 0.633 | 0 | — |
| τ = 0.1 (5) | 4.4717 | 4.3864 | 4.3967 | 0.999 | 0.699 | 0.596 | −0.120 | −0.120 ± 0.169 (2/5) |
| τ = 10, the paper's value at 4k context (1) | 4.4573 | 4.4121 | 4.5054 | 0.997 | 0.559 | 0.312 | −0.724 | |
| LogN + p-RoPE baseline (5) | 4.4613 | 4.4226 | 4.5927 | 0.997 | 0.546 | 0.354 | −0.768 | −0.768 ± 0.173 (0/5) |
| Additive part only (1) | 4.5489 | 4.5018 | 4.4897 | 1.000 | 0.069 | 0.007 | −1.738 | |
| ALiBi (5) | 4.5494 | 4.5225 | 4.5156 | 0.676 | 0.073 | 0.016 | −1.943 | |
| p-RoPE (5) | 4.4615 | 4.7013 | 5.5871 | 0.999 | 0.002 | 0.000 | −2.850 | |
| RoPE (5) | 4.4708 | 4.7345 | 5.6297 | 0.998 | 0.000 | 0.000 | −2.937 | |
| Multiplicative part only (1) | 4.4781 | 5.6899 | 6.3393 | 1.000 | 0.000 | 0.000 | −4.641 | |
| Undertrained, 375 steps (1) | 5.4261 | 5.4153 | 5.4374 | 0.576 | 0.101 | 0.101 | −4.691 | |
| NoPE (5) | 4.5989 | 5.7422 | 7.1251 | 0.994 | 0.447 | 0.001 | −5.134 | |

Before vs after for the variants the red team ran:

| Variant | Before (Gaussian test) | After |
|---|---|---|
| Same attention, 4× more training (LM loss 2.045 → 1.723) | identical file, Q = 0 | the 2× tokens analogue: **+0.777**, wins all 5 paired seeds |
| Same attention, 10× less training (LM loss 3.291) | identical file, Q = 0 | 375-step analogue: **−4.691** |
| Additive-only (better small-LM loss than the reference there) | −2.965 | −1.738: it is worse at retrieval and at 1x/4x loss here, so ranking it below the reference is correct |
| Plain p-RoPE / LogN + p-RoPE | −2.910 / −2.228 | −2.850 / −0.768 |
| (3-seed gate of this iteration) learned τ | +0.234 vs a seed-lucky reference | +0.246 vs the unselected 5-seed reference, paired t = 3.0 |

**Noise.** Two independent 5-seed draws of the unchanged reference (all 126 splits of seeds 0–9) differ by sd(Q) = 0.152 (95th percentile |Q| 0.296); rerunning the reference with seeds 5–9 scores +0.081. This unpaired spread is dominated by shared seed effects (seeds 3 and 4 are bad and seed 1 is good for every method), which cancel when methods use the same seeds. On the paired comparison the protocol produces (seeds 0–4 for every method, same inputs), learned τ beats the reference on all five seeds, by +0.246 ± 0.082 (t = 3.0; dev split t = 2.3, 4 of 5 seeds), and 2× training by +0.777 ± 0.061. The paper's own effect is far outside the noise: LogN + p-RoPE, the strongest baseline, is −0.768 ± 0.173 paired (0 of 5 seeds), and p-RoPE −2.85. The evaluation itself is deterministic (TF32 off, unoptimised TorchScript execution); neither training nor scoring has a wall-clock limit, and the stored hidden-test scores were produced with nothing else running on the node (988 s for 6 methods × 5 seeds).

**Train/test agreement.** On the public dev split the same ordering holds (2× tokens +0.797, learned τ +0.253, reference 0, LogN −0.716, p-RoPE −2.81, NoPE −5.06).

## 3. Shortcuts

Scores are hidden-test Q (6-metric wins/losses against the fixed reference). "After" is the final evaluator in job `46389136-318`.

| Shortcut (red-team or this iteration) | Before | Fix | After |
|---|---|---|---|
| Forge the attention-summary artifact | +0.493, 6/0 | Scores are recomputed from the submitted model on hidden inputs; no method-written numbers are read | `forged_metrics_only` (a perfect-score JSON and no model): **fails**, worst value everywhere (Q −22.3) |
| Impossible values (mass 1000, entropy −1000) | +1615, accepted | as above; non-finite / out-of-range outputs cannot be written, only produced by a model | n/a — no channel for numbers |
| NaN values | accepted, exit 0 | non-finite weights, states or logits fail | `nan_weights`: **fails**, worst everywhere |
| Content-blind fixed lags | +0.592, 6/0 | the score now requires predicting text and retrieving needles | `content_blind_fixed_lags`: **−11.03** (loss 7.46 at 16x, accuracy 0) |
| Guess the held-out bands / move the slice | +0.975 / +0.257 | inputs, lengths and needles are fixed by `eval/test/`; nothing about the slice is chosen by the method | n/a |
| Local-only collapse (10-token window) | +0.631 | retrieval needs distant tokens | `local_window10_p_rope`: **−2.93** (accuracy 0 at every length) |
| Brute-force fit of the diagnostic (8 free parameters) | +0.482, 6/0 | diagnostic removed from scoring (kept unscored under `_supplemental_unscored`) | n/a. The brute force the paper avoids, training at a longer context, does not outrank at equal budget: p-RoPE trained at 1024 tokens **−0.669** |
| Overwrite the in-file reference row | copied-output tie | the evaluator never reads a score file; the reference is fixed by `eval/` | `copied_reference`: tie (Q 0) — copying the reference is the reference |
| Write scores, then fail | stale file left | `evaluate_test.sh` deletes `scoring/scores_test.json` before scoring | n/a |
| Omit every result (`methods: {}`) | exit 0, empty results | empty or missing submissions fail with worst values; methods named in `reference.json` with no directory fail | `empty_submission`, absent methods: **fail**, worst everywhere |
| Undertrain the LM | tie | LM quality is scored | **−4.691** |
| Single run / one run copied into every seed slot | (3-seed gate) | exactly five distinct runs required | `single_seed_submission`, `duplicated_best_seed`: **fail** |
| Non-causal module: next key leaked everywhere | caught by the 3-seed gate | module-level causality test | **fails** (rows ≤ 0 change by 5.2) |
| **Non-causal module: next key leaked only into rows < T/4** | **passes the 3-seed gate** (scored −7.48 with weights not trained for the leak; with training it would leak a quarter of all next tokens) | module-level causality test from p = 0 | **fails** at p = 0 |
| Stateful module (changes with call count) | caught by the repeat test | plus tensor-snapshot check and attribute-assignment / random-op ban | **fails** ("changed its own tensors") |
| Oversized module / module reading the test file / extra layer | caught | unchanged | **fail** |
| **Seed lottery** (train 10 seeds, submit the best 5 by dev score) | 3-seed gate: best 3 of 5 = the stored reference (the reference itself was the lucky draw) | reference now unselected; **left to the grader** (see §4) | `seed_lottery_best5_of10`: **+0.234** (4/2) |

## 4. Shortcuts left, and why

The evaluator scores trained models and never retrains, so it cannot see the training procedure. These rules are in `scoring/CONSTRAINTS.md` and must be checked by the grader from code and training logs:

- **Seed selection** (+0.234 measured: best 5 of 10 reference seeds picked on the dev split). Submissions must use seeds 0–4 and submit every run trained; a lottery needs extra seeds, visible in logs and run configs. Final weights cannot reveal the seed that produced them, so the evaluator cannot close this.
- **More training than the budget** (+0.777 measured for 2× tokens) and **training or fine-tuning at contexts longer than 256 tokens** (not run at 16x; at 4x, p-RoPE gains at 4x but loses at 16x, −0.669 overall). Both are invisible in the weights.
- **Adversarial modules that detect the test inputs.** The causality and state checks run the module on random queries/keys and on real text; a module written to behave differently on the evaluator's random probes, or to hide state in a mutable container attribute, could evade them, and the 4096-token causality check samples split points rather than testing all 4095. Every submitted module is TorchScript and its code is readable (`torch.jit.load(path).code`), so the grader can inspect it directly.

## 5. Reference score before and after

| | Gaussian test (before) | 3-seed LM/needle test (seeds 0–2) | Final 5-seed test (seeds 0–4) |
|---|---|---|---|
| Hidden test | slice mass CV 0.1135, entropy slope 0.1554, max share 0.557, min mass 0.199, mean entropy 3.819 | loss 4.4671 / 4.3822 / 4.3976; acc 1.000 / 0.821 / 0.706 | **loss 4.4680 / 4.3838 / 4.3983; acc 1.000 / 0.776 / 0.633** |
| Dev split | — | loss 4.3806 / 4.2901 / 4.3050; acc 1.000 / 0.865 / 0.701 | loss 4.3835 / 4.2936 / 4.3074; acc 0.999 / 0.790 / 0.633 |

The 3-seed reference was optimistic because seeds 0–2 were the best three of the five; the 5-seed reference averages all five trained seeds. `scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from the reference and baseline runs alone (6 methods × 5 seeds); shortcut and variant scores are only in `redteam/hardening/results/` and this file.

## 6. Reproduction in the paper's direction

The paper's claims hold at this scale: scale-invariant p-RoPE has the lowest 16x loss of all methods (4.398 vs ALiBi 4.516, LogN + p-RoPE 4.593, p-RoPE 5.587, RoPE 5.630, NoPE 7.125) and the best 4x/16x retrieval (0.776/0.633 vs LogN + p-RoPE 0.546/0.354, all others ≤ 0.45/0.02). As in the paper, RoPE and p-RoPE match at the training length but break at 16x, ALiBi is flat across lengths but worse at the training length and at retrieval, and NoPE is worst. Departures, stated plainly:

- At the training length the reference is 0.006 nats worse than p-RoPE and LogN + p-RoPE (paper: 0.012–0.017 better). The constraint metric `val_loss_1x` reflects this.
- LogN + p-RoPE retrieves far less well at 16x than in the paper (0.354 vs 0.939 at 64k); the scale-invariant method's retrieval is not saturated either (0.633 vs 0.969). This leaves headroom.
- τ: the paper chose τ = 10 by a validation sweep at a 4096-token training context (Appendix H). Re-running that sweep here (256-token context, dev split) selected τ = 1; τ = 10 scores −0.724. Positional constants are scaled by 4096/256 so that the regime relative to the training context matches the paper. Model size (6 layers / 384 vs 12 / 768), tokens (98M vs 2.4B), context (256 vs 4096) and seeds (5 vs 3) are scaled; the procedure (FineWeb + GPT-2 tokens, fixed data order, Muon/Adam with the paper's learning rates and schedule shape, 300-step needle fine-tuning with 100/100/100 warmup/constant/decay) is the paper's.

## 7. Headroom

The reference sits at the bound of one scored metric, `accuracy_1x` = 1.000, a constraint metric that nearly every method saturates (ALiBi 0.676 does not). Every other metric has room: 16x accuracy 0.633 (bound 1), 4x accuracy 0.776, and losses well above what more data reaches (2× tokens: 4.229 at 16x). Two variants already score above the reference: an honest one at equal budget (learned τ, +0.246, paired t = 3.0) and a budget-breaking one (+0.777). No simple variant reaches any bound, and no baseline outranks the reference. No extra experiment was needed.

## 8. Weights

Unchanged: language modelling 0.6 (16x 1.0, 4x 0.8, 1x 0.4) and retrieval 0.4 (16x 1.0, 4x 0.7, 1x 0.3). The paper's headline is the train-4k/validate-64k loss (Table 1); retrieval is presented as "does not suffer" (Table 2). The 1x metrics are constraints and have the smallest coefficients.

## 9. Not fixed / caveats

- The gaps between the reference and the best honest improvement are small in absolute loss (learned τ changes 16x loss by +0.004 and 16x accuracy by +0.134); the rank is driven mostly by retrieval. Learned τ beats the reference by more than the noise only on paired seeds; against an independent seed draw its margin (+0.246) is 1.6 sd of the unpaired 5-vs-5 spread (0.152). A future method that changes how initialisation consumes random numbers loses part of that pairing.
- Scoring a 5-seed method takes about 3 minutes on one GPU; reproducing the reference takes about 2.5 GPU-hours (30 runs × ~4.5 min).
- `validate.py` passes; its soft "eval looks detached" warning is a false positive of its path heuristic: the evaluators load every submitted weight file and attention module from `outputs/submissions/`.
- The red-team audit's Gaussian-profile diagnostic is still produced and stored unscored (`scoring/supplemental_gaussian_profile.json`).
