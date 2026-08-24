#!/usr/bin/env bash
# One-command two-GPU full fine-tuning A/B run using the lightweight shared
# bottleneck adapter.  The pretrained and random branches run concurrently.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python scripts/run_mvsec_10k_vs_random.py --protocol finetune "$@"
