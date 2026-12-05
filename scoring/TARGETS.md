# Evaluation Targets

All targets are scored by `bash scripts/evaluate_test.sh` (hidden test, no arguments) and developed against `bash scripts/evaluate_train.sh` (public development split). Both read the five-seed submission in `outputs/submissions/<method>/seed*/` (format: `briefing/evaluation.md`).

## Primary: lm_length_generalization (weight 0.6)

Zero-shot language-modeling length generalization of a model trained at 256 tokens.

- **Primary metric**: `val_loss_16x` (lower is better; coefficient 1.0)
- **Also scored**: `val_loss_4x` (lower is better; coefficient 0.8)
- **Constraint metric**: `val_loss_1x` (lower is better; coefficient 0.4) — in-distribution quality must not be sacrificed.

## Secondary: needle_retrieval_length_generalization (weight 0.4)

Exact retrieval of three city/7-digit-number facts from held-out text after fine-tuning only at 256 tokens.

- **Primary metric**: `accuracy_16x` (higher is better; coefficient 1.0)
- **Also scored**: `accuracy_4x` (higher is better; coefficient 0.7)
- **Constraint metric**: `accuracy_1x` (higher is better; coefficient 0.3) — retrieval at the training length must not be lost.

## Feasibility constraints (enforced by the evaluator)

A submission that breaks any of these scores the worst value of every metric: fixed model architecture and weight shapes, five distinct seed runs, finite outputs, an attention module that is small, deterministic, stateless and causal. See `scoring/CONSTRAINTS.md` for the training-procedure constraints that the evaluator cannot check.

## How to run

```bash
bash scripts/download.sh          # FineWeb shards (needs internet)
bash scripts/method.sh            # reference method, 5 seeds  -> outputs/submissions/scale_invariant_p_rope/
bash scripts/baseline.sh p_rope   # likewise logn_p_rope, rope, alibi, nope
bash scripts/evaluate_train.sh    # development split -> scoring/scores_train.json
bash scripts/evaluate_test.sh     # hidden test       -> scoring/scores_test.json
```

The paper's own numbers (162M model, 4k/16k/64k) are kept for reference under `_paper_reported` in `scoring/reference.json`; they are not on this benchmark's scale and are not targets.
