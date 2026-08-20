#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python scripts/run_mvsec_10k_vs_random.py "$@"
