#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOB_PYTHON="${JOB_PYTHON:-python}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen3-VL-8B-Instruct}"
DATA_JSON="${DATA_JSON:?Set DATA_JSON to the input JSON file}"
IMAGE_ROOT="${IMAGE_ROOT:?Set IMAGE_ROOT to the image directory}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs/live_google}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

if [[ -z "${SERPER_API_KEY:-}" ]]; then
  echo "SERPER_API_KEY is required for Google retrieval through Serper." >&2
  echo "Export the key in your shell; never place it in this script." >&2
  exit 2
fi

mkdir -p "${OUTPUT_ROOT}"
"${JOB_PYTHON}" "${ROOT}/scripts/check_prompt_integrity.py"
"${JOB_PYTHON}" "${ROOT}/supplementary_experiments/threshold_free_live_pipeline.py" \
  --vals "${DATA_JSON}" --img_base_dir "${IMAGE_ROOT}" \
  --output_file "${OUTPUT_ROOT}/results" \
  --vllm_url "${VLLM_URL}" --vllm_model_name "${MODEL_NAME}" \
  --concurrency 16 --sample_concurrency 16 --no_shuffle \
  --max_samples "${MAX_SAMPLES}" --online_serper \
  --online_serper_cache "${OUTPUT_ROOT}/serper_cache.jsonl" \
  --serper_cache "${ROOT}/cache/empty_serper_cache.jsonl" \
  --wiki_cache "${ROOT}/cache/empty_wiki_cache.jsonl" \
  --no_wiki --force_rerun
