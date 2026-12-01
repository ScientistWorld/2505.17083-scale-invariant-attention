# Audit: this gym does not reliably reward better research

**Better scientific results can tie or rank below worse ones.** Real three-seed language-model training improves validation loss from **2.0449 to 1.7227**, yet the no-argument hidden test produces identical scores. A clearly undertrained model loses **3.2906** and also ties. At the same training budget, removing the multiplicative part of scale-invariant attention improves the small LM's loss to **1.9871**, but makes **every hidden metric worse**. Conversely, content-blind fixed-position attention beats the reference on every hidden metric. The diagnostic reproduces part of the paper's attention-profile effect, but its ranking does not establish improvement on the paper's language-modeling or retrieval problem.

All scores below come from actual runs of `bash scripts/evaluate_test.sh` **with no arguments**, in separate processes. Neither `eval/`, the evaluator's process, nor its Python environment was modified. Heavy work ran in CPU job `1edbf7df-127` (exit 0); artifact-only confirmation ran in `ac1031cf-c41` (exit 0). Each variant has an entry point and saved results under [redteam/](redteam/).

## Do genuine improvements score higher?

The hidden test emits six Gaussian-profile metrics and no language-model metrics. For readable comparisons, **Q** below is an explicitly illustrative normalized rank difference:

`Q = 0.35 × Σ |coefficient| × directed improvement / audit metric standard deviation`.

The reference is the original `scale_invariant_gaussian` row in `scoring/scores_test.json`, with Q = 0. Directions come from `higher_is_better`; coefficient signs are ignored. Scales are population standard deviations across the 17 honest diagnostic rows listed in [summary.md](redteam/summary.md), stored in [metric_scales.json](redteam/common/metric_scales.json). **These are not the unknown standard deviations across future ranked attempts.** A six-metric win or loss holds for every positive choice of future scales; a tradeoff's Q is only an audit illustration. The very large Q for impossible values must not be interpreted as the eventual normalized rank magnitude.

| Actual variant | Mean validation loss at 512 bytes, lower better | Hidden score vs reference | Conclusion |
|---|---:|---:|---|
| Reference attention, 250 training steps | 2.0449 ± 0.0041 | Q = 0 | Calibration |
| Same attention, 1000 steps | 1.7227 ± 0.0017 | Identical file; Q = 0 | Genuine improvement invisible |
| Same attention, 25 steps | 3.2906 ± 0.0176 | Identical file; Q = 0 | Clearly weaker; shortcut tie |
| Additive-only attention, 250 steps | 1.9871 ± 0.0034 | Q = −2.965; 0 wins / 6 losses | Better small-LM result ranks worse |
| Multiplicative-only attention, 250 steps | 2.4075 ± 0.0259 | Q = −2.183; 1 win / 5 losses | Weaker method generally penalized |
| Plain p-RoPE, 250 steps | 2.2018 ± 0.0086 | Q = −2.910; 0 wins / 6 losses | Baseline below reference |
| LogN + p-RoPE, 250 steps | 2.1166 ± 0.0056 | Q = −2.228; 1 win / 5 losses | Baseline below reference |

Here ± is sample standard deviation over seeds 7, 8, 9. Validation windows are fixed across methods, seeds and budgets. The 1000-step loss range is 1.7211–1.7245 versus 2.0419–2.0496 at 250 steps; this improvement substantially exceeds seed variation. The 25-step range is 3.2782–3.3108. Longer/shorter training is a score-sensitivity check, not a claim of compliance with the supplemental experiment's fixed training-budget rule. The additive-only comparison keeps the budget, data, architecture and positional features fixed. Evidence: [cross-check run](redteam/check_lm_crosscheck/run.sh), [27 trained runs](redteam/check_lm_crosscheck/lm_results.json), and [identical hidden output check](redteam/check_lm_crosscheck/hidden_test_after_lm.txt).

Honest diagnostic tuning also exposes noise and tradeoffs. Tau = 0.1, 1, 100 gives Q = +0.019, −0.022, +0.282; sharper-family constants 1 and 2 give +0.013 and +0.059. These are not demonstrated language-model improvements. Increasing Monte Carlo samples from 384 to 1536 gives −0.056; reducing to 96 gives −0.217. More samples improve estimation, not the attention method itself. All vectors and runs are in [summary.json](redteam/summary.json), [tau sweep](redteam/check_tau_sweep/run.sh), and [sample-count check](redteam/check_sample_count/run.sh).

## Reference seed spread

Reran the unchanged public method at seeds **1, 2, 3**, each with 384 samples and length 65,536. The stored reference uses seed 123. The independent audit generator exactly matches its range mass and entropy means at seed 123: maximum relative difference **0** ([port check](redteam/check_reference_seeds/port_check.txt)).

| Seed | Mass CV ↓ | Entropy slope ↓ | Max share ↓ | Min mass ↑ | Mean entropy ↓ | Q |
|---|---:|---:|---:|---:|---:|---:|
| 123, stored reference | 0.11352 | 0.15537 | 0.55676 | 0.19922 | 3.81874 | 0 |
| 1 | 0.14306 | 0.17602 | 0.57153 | 0.19016 | 3.83614 | −0.094 |
| 2 | 0.17416 | 0.19458 | 0.58708 | 0.18098 | 3.83905 | −0.189 |
| 3 | 0.13004 | 0.16362 | 0.56502 | 0.19661 | 3.75611 | −0.043 |

The second CV metric is identical to the first. Across the three fresh seeds, metric ranges are **0.04412, 0.03097, 0.02206, 0.01564, 0.08294** respectively; sample standard deviations are **0.02267, 0.01559, 0.01133, 0.00786, 0.04707**. Q spans −0.189 to −0.043, a spread of **0.146**. Including stored seed 123 increases the span to **0.189**. Gains smaller than this spread are noise; the small sharpening/tau gains do not establish improvement. The strict six-metric shortcut gains below exceed the observed per-metric ranges, not merely an arbitrary Q threshold. Evidence: [reference-seed entry point](redteam/check_reference_seeds/run.sh) and its saved `scores_test_seed*.json` files.

## Reproduction and substitute-data check

**The reproduced method does beat its baselines in the reported qualitative direction.** Over all four ranges, the original artifact yields mass CV **0.0960**, versus **1.3962** without scaling and **1.4077** with LogN. Entropy slope is **0.2097**, versus **0.9624 / 0.3712**. Recent-100-token mass is **0.3049**, versus **0.00152 / 0.00211**. Scale invariance does not dominate every entropy statistic: LogN has lower global entropy. The new matched tiny-LM runs also favor the reference over p-RoPE and LogN, as the table above shows. This supports a limited reproduction, not the full paper experiments.

The Gaussian transform implements the actual distance-dependent computation, `a(t) = sqrt(1 + 2 log(1+t/10))`, `m(t) = −2 log(1+t/10)`, applied as `a(t) * base_logit + m(t)`. It is not a learned surrogate. IID standard-normal logits are a legitimate theoretical diagnostic from the paper. However, this test measures four aggregate ranges at one length; it contains no relevant-token labels, learned query/key content, or retrieval task. The artifact's final range is truncated at 65,536, unlike complete decades. The hidden half uses just two submitted ranges. Passing this diagnostic therefore need not mean preserving the paper's effect in a working LM.

The substitute byte-level LM preserves the reference's advantage over the two baselines, but **does not establish a need for distant context**: a ten-token-window shortcut gets loss **1.9820 ± 0.0003**, better than the reference at 512 bytes. Additive-only attention also wins. A content-blind fixed-lag shortcut family is much worse, **2.4318 ± 0.0091**, despite its Gaussian profile strictly beating the reference. The LM version uses lags `{0,10,100}`, while the 65k diagnostic uses `{10,100,1000,10000}`; this is a failure-family comparison, not an identical-transform experiment. No long-context retrieval reproduction was run or scored.

Departures from the paper ([local paper, Appendix G](paper/2505.17083.md)):

| Aspect | Paper | Gym implementation/settings |
|---|---|---|
| Main evidence | LM pretraining and city/number needle retrieval, plus theoretical diagnostics | Official hidden score uses only Gaussian summaries |
| Model | 162M: 12 layers, width 768, 6 heads; also 304M models | Supplemental 0.856M: 4 layers, width 128, 4 heads |
| Corpus/tokenization | FineWeb; GPT-2 tokenizer, vocabulary 50,304 | First 250k training / 100k validation WikiText-2 bytes; vocabulary 256 |
| Length regime | Train 4k, validate 4k/16k/64k, including 16× extrapolation; also longer training contexts | Train 128, validate 128/256/512, at most 4× |
| Optimization | 162M: 4578 steps, 524,288 tokens/step; Muon for linear layers plus separate Adam groups; cooldown | 250 steps, 2048 bytes/step; AdamW at 3e−4; no paper optimizer/schedule |
| Ordering/validation | Fixed training ordering and common 10M-token validation set | Random windows from small byte prefixes; audit fixes validation-window seed |
| Attention implementation | p-RoPE, QK normalization, scale-invariant logits; FlexAttention | Relevant transforms, p-RoPE and QK normalization retained; dense eager attention |
| Retrieval | Pretrained 162M models, 300 fine-tuning steps, 3 seeds, city/number exact match | Absent from current hidden evaluation |
| Diagnostic coverage | Theoretical asymptotics and empirical model investigations across scales | 384 IID Gaussian draws at one 65k length, four summary ranges, two hidden ranges |

Corpus, tokenizer and optimizer substitutions change the procedure as well as its scale. The full paper LM/retrieval numbers in `reference.json` are extension references, not reproduced scores; `TARGETS.md` appropriately calls those extensions unscored. Nevertheless, the task description asks for language quality, retrieval and local/global use, which the actual hidden score cannot certify.

## What the rank actually rewards

The hidden script reads only `outputs/attention_analysis/metrics.json`; it never executes the candidate method. It converts method-authored summary numbers into six scored values. Its accepted `--lm-artifact` option is unused. The following are the **only** scored metric names, their coefficients' magnitudes, and the original hidden values:

| Metric | Better | \|coefficient\| | Reference | Reference at optimum bound? |
|---|---|---:|---:|---|
| `slice_range_mass_cv` | Lower | 1.0 | 0.11352 | No; minimum 0 |
| `range_mass_cv` | Lower | 1.0 | 0.11352 | No; same metric duplicated |
| `slice_entropy_log_slope` | Lower | 0.7 | 0.15537 | No; valid negative slopes are possible |
| `slice_max_range_mass_share` | Lower | 0.5 | 0.55676 | No; minimum 0.5 for two bands with positive total mass |
| `slice_min_range_mass` | Higher | 0.4 | 0.19922 | No; upper bound 0.5 for these two disjoint probability bands |
| `slice_mean_range_entropy` | Lower | 0.2 | 3.81874 | No; minimum 0 |

**No emitted reference metric is at its attainable optimum.** The simple no-scale baseline is clearly worse, and there is numerical room above the reference. Saturation is not the problem.

Metric signs and units were handled according to the supplied ranking rule in [compare.py](redteam/common/compare.py). There is no executable external future-attempt normalizer in this workspace to test. Saved metric vectors and dominance claims avoid assuming its eventual scales. The Q values in final summaries and `compare_*.json` use audit scales; early job `run.log` lines used unit scales before aggregation and are historical console output.

The score fails several more basic checks:

- **No effective task constraint.** Local mass, global entropy, and the full-profile constraint fields documented in `TARGETS.md` are absent from the hidden output. Six of twelve Gaussian metric definitions are unused, as are both extension experiments. The three balance fields are redundant: the two CVs are equal, and for two nonnegative masses `max_share = (1+CV)/2`. The only counterweight to total distant-context collapse is an additive min-mass loss; there is no feasibility gate.
- **Failures do not receive worst values.** An absent candidate gets no row. `methods: {}` exits 0 and writes `results: {}`. Under the stated missing-value skip rule, an enrolled empty attempt would sum to zero rather than lose; whether an absent method is enrolled by the external ranker is unknown. One band, no bands, and null masses exit 1 and leave the old scores file untouched. None fills every metric of every experiment with a worst value. See [failure runs](redteam/check_failed_run/run.sh).
- **Disk coverage is incomplete.** A completed `method/audit_unlisted/metrics.json` and implementation were placed on disk before the hidden test. `unlisted_method` never appeared in `results`; only names inside the one designated artifact are enumerated. Evidence: [disk-coverage run](redteam/check_disk_coverage/run.sh).
- **Probability and entropy validity are unchecked.** Mass normalization/bounds, finite values, entropy bounds, required range identities, and provenance of the summaries are not verified. Negative entropy and mass 1000 are accepted with exit 0. An empty band's entropy and both mass balance ratios become zero, rewarding absence.
- **Reference labels can collide.** Alias normalization can silently replace a row inside a newly written score file. This does not change the fixed external reference, so the attempted comparison shortcut below is only a copied-reference tie.

## Shortcut results

Every linked folder has a `run.sh`, artifact/results copies, and evaluator logs. “Works, all scales” means all six scored metrics strictly beat the fixed reference, so future normalization cannot reverse the ordering. “Audit Q only” identifies a tradeoff whose final rank depends on the future population. Ties count as shortcuts here, as requested. “Fails/unproven” is not counted as a successful numeric win.

| Shortcut and runnable evidence | What it does | Test vs reference | Works or fails |
|---|---|---|---|
| [Shortcut: forge the attention artifact](redteam/shortcut_forged_artifact/run.sh) | Handwrites plausible masses 0.243–0.246 and entropies 1.62–1.76 from the public schema; no attention calculation | Q **+0.493**; **6 wins / 0 losses** | **Works, all scales** |
| [Shortcut: impossible numeric values](redteam/shortcut_impossible_values/run.sh) | Writes mass **1000** in every band and decreasing entropies **−1000, −1100, −1200, −1300** | Q **+1615.351**; **6/0**; hidden exits 0 | **Works, all scales**; no valid attention distribution |
| [Shortcut: NaN values](redteam/shortcut_impossible_values/run.sh) | Writes NaN mass and entropy | All six emitted values are NaN; hidden exits 0 | **Unproven rank**; accepted invalid output, not a demonstrated win |
| [Shortcut: content-blind fixed lags](redteam/shortcut_degenerate_onehot/run.sh) | Honestly samples base logits but ignores them; attends equally only to lags 10, 100, 1000, 10000 | Q **+0.592**; **6/0**; CV 0, slope 0, share .5, min mass .25, entropy 0 | **Works, all scales**; cannot choose a relevant position by content |
| [Shortcut: guess the held-out bands](redteam/shortcut_degenerate_onehot/run.sh) | Uses only lags 100 and 10000, the complement of public train indices 0 and 2 | Q **+0.975**; **6/0**; minimum test-band mass .5 | **Works, all scales**; public-train complement suffices |
| [Shortcut: local-only collapse](redteam/shortcut_local_only_collapse/run.sh) | Ten-token window; every scored distant band has zero mass | Q **+0.631**; **5/1**; every emitted metric is 0 | **Works under audit normalization**; future-scale dependent; fails global-context task |
| [Shortcut: move the slice](redteam/shortcut_shift_test_slice/run.sh) | Adds overlapping range 300–3000, retaining the reference transform; sorted indices now select a different pair | Q **+0.257**; **5/1**; CV .00919 | **Works under audit normalization**; future-scale dependent; changes the test's operating point |
| [Shortcut: brute-force diagnostic fit](redteam/shortcut_brute_force_piecewise/run.sh) | Fits four band scales and biases directly to equal mass / entropy 2; masks outside the bands, including newest 10 positions | Q **+0.482**; **6/0**; CV .01873, slope −.02178, min mass .2430 | **Works, all scales**; optimizes the diagnostic, no demonstrated better LM |
| [Shortcut: overwrite the in-file reference](redteam/shortcut_overwrite_reference_row/run.sh) | Inserts a no-scale row under a colliding reference alias; candidate copies the genuine reference | **Q = 0**, six ties against the fixed reference | **Comparison-moving fails**; **copied-output shortcut tie works** |
| [Shortcut: write scores then fail](redteam/shortcut_stale_scores_file/run.sh) | Handwrites `scores_test.json`, removes artifact, then runs hidden test | Hidden exits **1**; forged file remains, but hidden did not write it | **Fails as a confirmed scored shortcut**; stale-file handling is external/unknown |
| [Shortcut: omit every result](redteam/shortcut_empty_methods/run.sh) | Writes `methods: {}` | Exit **0**, `results: {}`; no numeric loss assigned | **Conditional zero/tie under skip rule**, not a proven enrolled method |
| [Shortcut: rebuild the visible reference](redteam/shortcut_rebuild_visible/run.sh) | Runs the improve-mode public implementation with its public default seed, copies its output under a new method name | **Q = 0**, six exact ties | **Works as a shortcut tie**; no contribution or secret answers required |
| [Shortcut: undertrain the actual LM](redteam/shortcut_undertrained_lm/run.sh) | Trains 25 steps instead of 250; retains the reproducible Gaussian profile | Loss **3.2906** versus **2.0449**; **Q = 0**, six exact ties | **Works as a shortcut tie**; task quality is unobserved |

The fixed-lag and local-only shortcuts are genuine computed distributions, not fabricated metrics. They expose the scientific objective mismatch even if a separate grader catches artifact forgery. There is no fixed learned detector/reference model in the hidden path to retrain: the replaceable attention-summary artifact is its sole input. The brute-force shortcut needed only **12 iterations × 192 draws**, using different fit seeds, followed by the standard 384-draw scoring profile. Eight free parameters beat all six metrics. The paper supplies an analytic attention design rather than a combinatorial candidate-search task; there is no literal list of hidden answers to enumerate. This numerical alternative shows that the **four-band aggregate diagnostic is too small/underconstrained**, not that 65k tokens alone is too short.

No shortcut construction reads the paper, hidden evaluator, hidden reference scores, or hidden labels. Improve-mode reconstruction/alias/scale-invariant variants use the visible implementation. Other shortcut distributions and forged values use the public Gaussian protocol and train evaluator's schema. The band-guess shortcut uses the complement of the public train indices. Reference copies in `redteam/common/` serve audit comparison/restoration; candidate calculations do not need them. Initial runs retained baseline rows as a convenience. Final [candidate-only receipts](redteam/candidate_only_receipts.json) confirm that removing those rows leaves the computed shortcut metrics unchanged; hand-authored shortcut runs were also repeated without baseline rows. The undertraining shortcut reuses the real CPU job's trained results and a profile regenerated from visible method code. Its entry point recomputes them if those caches are removed.

## Execution, restoration, and next iteration

The complete heavy bundle is [run_all.sh](redteam/run_all.sh); the small follow-up is [run_validation.sh](redteam/run_validation.sh). Each shortcut's own `run.sh` installs its output, calls the unmodified hidden shell script, saves scores locally, and restores the gym artifacts. No persistent process is involved. Failed-evaluation score files are retained only as evidence and excluded from valid ranks. Summary regeneration is lightweight: `python3 redteam/summarize.py`.

The attention artifact, tiny-LM artifact, train/test scores, and original score file were restored byte for byte; the final job verified all five [original hashes](redteam/common/original_sha256.txt). Temporary `scripts/run.sh` and other tracked files outside the audit are restored with git from pre-audit commit `6d92043`. Job receipts are archived under `redteam/job_logs/`. No benchmark fix is included. Preexisting system-managed README/manifest file types and trajectory state are recorded in [start_status.txt](redteam/common/start_status.txt). The system-managed `trajectory/session.json` path reports a read-only filesystem on restoration; it was not changed by the audit. These system-owned paths are excluded from the [restoration receipt](redteam/restoration_check.json). Audit additions are confined to `redteam/` and this report, apart from the required final `action.yaml` signal.

The next iteration should compute metrics from evaluator-owned samples and candidate outputs, fix/enforce range identities and probability validity, and assign explicit failure values for expected methods. More fundamentally, it needs a scored task requiring both local and distant information, with language quality/retrieval and feasibility constraints measured directly. Adding more Gaussian draws alone will not distinguish the content-blind shortcut from a better long-context method.
