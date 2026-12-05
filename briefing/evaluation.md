# Evaluation

## What is measured

Two experiments, both on models trained at a **256-token context** and evaluated zero-shot at 1x, 4x and 16x that length (256, 1024 and 4096 tokens):

1. **`lm_length_generalization`** — mean next-token cross-entropy (nats, lower is better) on held-out FineWeb text (GPT-2 tokens), cut into windows of 256, 1024 and 4096 tokens. The same 262,144 held-out tokens are used at every length. Metrics: `val_loss_1x`, `val_loss_4x`, `val_loss_16x` (headline: `val_loss_16x`).
2. **`needle_retrieval_length_generalization`** — exact-match retrieval. Each prompt is held-out FineWeb text with three needles `The special magic <city> number is <7 digits>.` inserted at random positions, followed by `\nAnswer:` and the response `<city>=<digits>;` for each needle in order of appearance. A needle counts only if its city token and all seven digit tokens are the model's argmax predictions (given the correct preceding response tokens). 96 prompts (288 needles) per length. Metrics: `accuracy_1x`, `accuracy_4x`, `accuracy_16x` (headline: `accuracy_16x`).

`val_loss_1x` and `accuracy_1x` are constraints: long-context gains must not cost quality at the training length.

Every metric is the **mean over five independently trained runs** (seeds). Retrieval at long contexts varies substantially from seed to seed, so differences smaller than the seed-to-seed spread are not improvements.

## Submission format

A method is a directory `outputs/submissions/<method>/` holding exactly five run directories `seed*/` (distinct weights). Each run directory holds:

| file | content |
|---|---|
| `lm_weights.pt` | `state_dict` of the fixed model after pretraining |
| `lm_attention.pt` | TorchScript attention-logit module used with `lm_weights.pt` |
| `needle_weights.pt` | `state_dict` of the fixed model after retrieval fine-tuning |
| `needle_attention.pt` | TorchScript attention-logit module used with `needle_weights.pt` |

The model architecture is fixed by the evaluator (it cannot be changed by a submission): vocabulary 50,304, width 384, 6 layers, 6 heads of dimension 64, no biases, untied output head. Weight keys and shapes: `tok_emb.weight` and `lm_head.weight` (50304×384); per layer `i`: `blocks.i.attn_qkv.weight` (1152×384), `blocks.i.attn_out.weight` (384×384), `blocks.i.mlp_in.weight` (1536×384), `blocks.i.mlp_out.weight` (384×1536). The forward pass is: gain-free RMS-normalized token embedding; per layer, `h = rms(x)`, `q, k, v = split(h @ W_qkv^T)` per head, `logits = module(q, k, layer)`, causal mask, softmax, `x += (att @ v) @ W_out^T`, then `x += relu(rms(x) @ W_in^T)^2 @ W_mlp_out^T`; finally `rms(x) @ W_head^T`.

The attention module is the one place a method controls how attention is computed: `forward(q, k, layer)` receives the raw per-head queries and keys `(B, 6, T, 64)` and returns pre-mask logits `(B, 6, T, T)`. Any normalization, scaling or positional information must be applied inside it.

## Validity gates

Any failure scores the method at the worst value of **every** metric of **both** experiments (loss `ln 50304 ≈ 10.83`, accuracy 0). A method named in `scoring/reference.json` with no directory on disk also fails.

- missing or unloadable files; not exactly five `seed*/` runs; two runs with identical weights;
- wrong weight keys or shapes; non-finite weights, hidden states or output logits;
- attention module larger than 262,144 tensor elements or 4 MB, or using file, storage, printing, random-number, dropout or attribute-assignment operations;
- attention module whose logits for a query row depend on queries or keys at later positions (tested directly on the module at 256, 1024 and 4096 tokens for every layer), or model outputs that change when later tokens change;
- attention module that changes its own tensors, or outputs that depend on earlier calls.

The evaluator recomputes every number from the submitted model's outputs on its own inputs; nothing a method writes is read as a score.

## Splits and commands

- `bash scripts/evaluate_train.sh` — public development split (held-out text from the FineWeb validation shard, public seed). Writes `scoring/scores_train.json`. Use it for any model selection.
- `bash scripts/evaluate_test.sh` — hidden test: same protocol on held-out text and needles only `eval/test/` holds. Writes `scoring/scores_test.json`. Takes no arguments and scores every method under `outputs/submissions/`.
- `bash scripts/evaluate.sh` — the development evaluator writing `scoring/scores.json`.

Scores are written under each experiment's `results`. Scoring needs one GPU (about 3 minutes per 5-seed method).

## Baselines

The reference runs include standard position-encoding and attention-scaling families trained with the identical pipeline and budget: rotary embeddings (`rope`), partial rotary embeddings (`p_rope`), a length-dependent logit scale with partial rotary embeddings (`logn_p_rope`), linear distance biases (`alibi`) and no positional information (`nope`).
