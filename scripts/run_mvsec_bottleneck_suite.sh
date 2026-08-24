#!/usr/bin/env bash
# One-command four-GPU suite: finetune/probe x pretrained/random, all launched
# concurrently on distinct GPUs.  This is the fastest controlled comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python scripts/run_mvsec_10k_vs_random.py --protocol both "$@"
