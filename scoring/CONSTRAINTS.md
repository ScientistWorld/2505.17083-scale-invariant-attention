# Scientist Constraints

The evaluator scores only the trained model. It cannot see how the model was trained, so the rules below are checked afterwards from your code and logs. Breaking one invalidates the attempt even if the score is higher: the question is which attention mechanism generalizes from short to long contexts **at a fixed training setup**, not how much training buys.

## Fixed training setup

- **Context length:** every training and fine-tuning sequence is at most 256 tokens. No training, fine-tuning, distillation or adaptation on longer sequences, and no stitching of short sequences into longer effective contexts.
- **Pretraining data and budget:** at most 3,000 optimizer steps × 128 sequences × 256 tokens (98.3M tokens) from the fixed-order FineWeb training stream (`data/fineweb.py`, training shards 1-2, consumed in order). No other corpus, no pretrained weights or embeddings.
- **Retrieval fine-tuning:** at most 300 optimizer steps × 64 prompts of 256 tokens, built with `data/needle_task.py` from the training stream only.
- **Model:** the fixed architecture (enforced); all attention-related parameters live in the attention module (at most 262,144 tensor elements, enforced).
- **Optimizer, schedule, initialization, losses and attention design are free** within this budget.

## Data use

- Never train on the FineWeb validation shard (it is the development split) or on any FineWeb shard other than the provided training shards.
- Select hyperparameters and designs on the development split (`scripts/evaluate_train.sh`) only.

## Seeds

- Submit exactly five runs that differ only in their random seed, use seeds 0-4, and submit every run you trained for that configuration. Do not train extra seeds and keep the best ones (seed selection inflates the mean by roughly the seed-to-seed spread).

## Attention module (enforced)

- `forward(q, k, layer)` must be a deterministic, stateless function of its inputs whose logits for a query position depend only on queries and keys at that position or earlier. No file access, random numbers, dropout or self-modification.

## Compliance Checklist

- [ ] All training and fine-tuning sequences ≤ 256 tokens.
- [ ] Pretraining ≤ 3,000 steps × 128 × 256 tokens of the provided training stream; fine-tuning ≤ 300 steps × 64 prompts.
- [ ] No validation-shard or extra-corpus training; no pretrained weights.
- [ ] Five seeds (0-4), all submitted, none selected by score.
- [ ] Model selection only on the development split.
