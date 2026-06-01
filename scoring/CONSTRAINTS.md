# Scientist Constraints

## Gaussian Diagnostic

For `gaussian_attention_profile`, use the fixed evaluator inputs: IID standard normal base logits, sequence length, sample count, distance ranges, and seed written by the benchmark script unless a new experiment name is added. This keeps improvements focused on attention behavior rather than easier random draws or shorter contexts.

## Full Language-Model Extension

For future language-model reproductions under `language_model_train4k`, use the same reported model scale family or document a smaller scale under a new experiment name. Do not compare a larger pretrained model against from-scratch baselines under the same experiment key.

## Supplemental Tiny Language Model

The tiny language-model run is supplemental and is not part of the official paper-number scoring contract. When using it as a diagnostic, keep the model size, public byte stream, training context length, evaluation context lengths, positional-feature budget, and training-step budget fixed unless adding a new experiment key. Improvements should come from the long-context attention strategy, not from a larger model, a different corpus, or longer training.

## Data

For language-model scores under the paper experiment keys, use the reported text source and tokenization with fixed train/validation ordering. For retrieval scores under `needle_retrieval`, use the fixed fact-retrieval task structure and do not train on validation contexts.

## Compliance Checklist

- [ ] Gaussian diagnostic uses the benchmark's fixed IID normal inputs and distance ranges.
- [ ] Paper-key language-model scores do not use a larger or pretrained model to replace from-scratch training.
- [ ] Paper-key retrieval scores are exact-match city-number retrieval and do not train on validation contexts.
