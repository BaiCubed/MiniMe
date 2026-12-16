#!/usr/bin/env bash
# One-line MiniMe evaluation.
# Usage: bash scripts/run_eval.sh <variant|baseline> <fold> [split]
#   variant  = v3_ep5 (MiniMe), c1_ep5, v3_ep5_nofb, ...      -> scripts/stage3/eval_v2.py
#   baseline = rag_topk_4b, full_history_4b, zero_shot_4b, ... -> scripts/remote/run_s4_base_method.py
# Env: DATA_ROOT (default ./data), OUT (default ./outputs/<split>), GPU (default 0)
set -euo pipefail
METHOD="$1"; FOLD="${2:-0}"; SPLIT="${3:-val}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data}"
OUT="${OUT:-${ROOT}/outputs/${SPLIT}}"
export PYTHONPATH="${ROOT}" CUDA_VISIBLE_DEVICES="${GPU:-0}" TOKENIZERS_PARALLELISM=false
COMMON=(
  --split "${SPLIT}"
  --crossfit-dir "${DATA_ROOT}/datasets/splits/crossfit_v1"
  --crossfit-json "${ROOT}/data/splits/crossfit_v1.json"
  --relabel-dir "${DATA_ROOT}/relabel"
  --checkpoints-dir "${DATA_ROOT}/checkpoints"
  --output-dir "${OUT}"
  --prereg-config-json "${ROOT}/configs/minime_selected_config.json"
  --personal-align-root "${DATA_ROOT}/repos/ACL26-PersonalAlign"
  --max-model-len 8192 --eval-batch-size 16 --execution-backend vllm
)
case "${METHOD}" in
  *_4b) python3 "${ROOT}/scripts/remote/run_s4_base_method.py" "${COMMON[@]}" --methods "${METHOD}" ;;
  *)    python3 "${ROOT}/scripts/stage3/eval_v2.py" "${COMMON[@]}" --fold "${FOLD}" --variants "${METHOD}" ;;
esac
