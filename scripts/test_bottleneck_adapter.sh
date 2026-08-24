#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export EVENT_SSL_DISABLE_CUDA_EXT="${EVENT_SSL_DISABLE_CUDA_EXT:-1}"
export PYTHONPATH="${PYTHONPATH:-.}"

echo "[1/2] Python syntax/bytecode check"
python -m compileall -q .

echo "[2/2] Adapter/DPT/depth CPU-reference regression suite"
# The repository's torch.multiprocessing Gloo bookkeeping test can hang in some
# container/test-runner environments.  It does not exercise the downstream
# adapter. Run it explicitly with RUN_DDP_TESTS=1 when the host supports it.
pytest -q tests --ignore=tests/test_pretrain_ddp_bookkeeping.py

VITS_DPT_CHECKPOINT="${VITS_DPT_CHECKPOINT:-pretrained/dinov2_vits14_kitti_dpt_head.pth}"
if [[ -f "${VITS_DPT_CHECKPOINT}" ]]; then
  echo "[optional asset] Real ViT-S/14 DPT checkpoint forward/backward smoke"
  python scripts/smoke_vits14_dpt.py --checkpoint "${VITS_DPT_CHECKPOINT}"
else
  echo "[optional asset] ViT-S/14 DPT checkpoint not found; skipping real-weight smoke"
fi

if [[ "${RUN_DDP_TESTS:-0}" == "1" ]]; then
  echo "[optional] pretraining DDP bookkeeping regression"
  pytest -q tests/test_pretrain_ddp_bookkeeping.py
fi
