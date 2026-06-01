# Evaluation

## Metrics

For language modeling, use mean validation cross-entropy loss at 4k, 16k, and 64k tokens. Lower is better. The main length-generalization metric is the 64k validation loss after training at 4k.

For retrieval, use exact-match accuracy on city-number pairs in long contexts. Higher is better. The main retrieval metric is 64k-context accuracy after training or fine-tuning only at 4k.

For attention-profile diagnostics, use:

- `range_mass_cv`: coefficient of variation of total attention mass across logarithmic distance ranges. Lower is better.
- `entropy_log_slope`: slope of within-range entropy against log distance. Lower is better and indicates increasing sparsity with distance.
- `local_100_mass`: total attention mass assigned to the most recent 100 tokens. Higher is better as a local-context constraint.
- `max_range_mass_share`: largest range mass divided by total measured range mass. Lower is better.

## Baselines and Targets

Reference results in `scoring/reference.json` include prior attention and position-handling families that address the same long-context generalization problem. The scored methods are compared on the same metric scales: lower loss for language modeling, higher exact-match accuracy for retrieval, and healthier distance-profile statistics for attention diagnostics.

## Evaluation Protocol

The main language-model protocol trains autoregressive models from scratch on fixed text streams at a short context length and evaluates fixed validation streams at the training length and longer context lengths. The retrieval protocol trains or adapts only at the short context length, then evaluates exact retrieval at short, medium, and long context lengths.

The currently scored gym target is an attention-profile diagnostic. A submitted method must write `outputs/attention_analysis/metrics.json` with per-method summaries over logarithmic distance ranges. `scripts/evaluate.sh` reads that artifact through code in `eval/` and writes `scoring/scores.json`; it does not import or rerun any method implementation.
