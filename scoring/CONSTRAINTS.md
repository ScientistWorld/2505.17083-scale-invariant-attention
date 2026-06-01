# Scientist Constraints

## Gaussian Diagnostic

For `gaussian_attention_profile`, use the fixed evaluator inputs: IID standard normal base logits, sequence length, sample count, distance ranges, and seed written by the benchmark script unless a new experiment name is added. This keeps improvements focused on the attention transformation rather than easier random draws or shorter contexts.

## Full Language-Model Extension

For future language-model reproductions under `language_model_train4k`, use the same model scale family as the paper's 162M GPT-style setup or document a smaller scale under a new experiment name. Do not compare a larger pretrained model against the paper's from-scratch baselines under the same experiment key.

## Tiny Language Model

For `tiny_lm_train_short`, keep the model class, training context length, evaluation context lengths, procedural stream generator, and training-step budget fixed unless adding a new experiment key. Improvements should come from attention-method changes, not from a larger model or longer training.

## Data

For language-model scores under the paper experiment keys, use FineWeb-derived GPT-2-tokenized streams with fixed train/validation ordering. For retrieval scores under `needle_retrieval`, use the fixed city-number task structure and do not train on validation contexts.

## Compliance Checklist

- [ ] Gaussian diagnostic uses the benchmark's fixed IID normal inputs and distance ranges.
- [ ] Paper-key language-model scores do not use a larger or pretrained model to replace from-scratch training.
- [ ] Paper-key retrieval scores are exact-match city-number retrieval and do not train on validation contexts.
