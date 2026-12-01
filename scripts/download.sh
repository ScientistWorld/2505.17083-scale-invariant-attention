#!/bin/bash
# Download all data needed for this environment (run on a node with internet).
# Idempotent: skips files that already exist.
#
# Estimated total download size: 0.6 GB
# Estimated disk usage: 0.6 GB
#
# FineWeb GPT-2-tokenized shards (the paper's pretraining corpus and
# tokenizer; modded-nanogpt .bin format, 100M tokens each) from the public
# Hugging Face dataset kjj0/fineweb10B-gpt2:
#   fineweb_train_000001.bin, fineweb_train_000002.bin  training stream
#   fineweb_val_000000.bin                              public development split
# The hidden test text is committed under eval/test/assets/ and is not fetched.
set -euo pipefail
cd /home/user
DEST=data/downloads/fineweb10B-gpt2
mkdir -p "$DEST"
BASE=https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main
for f in fineweb_val_000000.bin fineweb_train_000001.bin fineweb_train_000002.bin; do
    if [ ! -s "$DEST/$f" ]; then
        curl -L --fail --retry 3 "$BASE/$f" -o "$DEST/$f.part"
        mv "$DEST/$f.part" "$DEST/$f"
    fi
done
