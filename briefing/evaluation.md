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

Reference baselines include unmodified positional attention, position-encoding variants, global logit scaling, and linear-bias attention. The paper reports language-model validation loss and retrieval accuracy for these baselines and for the proposed system in `scoring/reference.json`.

## Evaluation Protocol

The main paper protocol trains GPT-style models from scratch on fixed FineWeb token streams and evaluates fixed validation streams at 4k, 16k, and 64k context lengths. The retrieval protocol fine-tunes at 4k on contexts containing city-number facts and evaluates exact retrieval at 4k, 16k, and 64k.

This reproduction first implements the paper's attention-profile diagnostic using IID Gaussian logits. The method writes an artifact under `outputs/attention_analysis/metrics.json`; `scripts/evaluate.sh` scores only that artifact through code in `eval/`.

The reproduction also includes a supplemental scaled language-model experiment. It trains a small GPT-style model from scratch at 128-token context on downloaded Wikitext-2 raw text and evaluates the same checkpoint at 128, 256, and 512 tokens. This is documented in progress notes rather than encoded as paper reference numbers because the paper's reported language-model table used FineWeb at much larger scale.
