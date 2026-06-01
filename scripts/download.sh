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
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This benchmark does not require external files for the first Gaussian
# attention-profile experiment. Future dataset/model fetches should write to
# workspace-local paths so a fresh clone is self-contained.

set -e

cd /home/user

mkdir -p data/downloads
echo "No external downloads are required for the Gaussian attention-profile benchmark."
