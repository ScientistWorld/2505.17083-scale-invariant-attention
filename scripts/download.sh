#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.013 GB
# Estimated disk usage after extraction: 0.013 GB
#
# The Gaussian attention-profile experiment requires no external files. The
# scaled language-model diagnostic uses the small Wikitext-2 raw text files.

set -e

cd /home/user

mkdir -p data/downloads
mkdir -p data/downloads/wikitext-2

for split in train valid test; do
    out="data/downloads/wikitext-2/${split}.txt"
    url="https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/${split}.txt"
    if [ ! -s "$out" ]; then
        curl -L "$url" -o "$out"
    fi
done
