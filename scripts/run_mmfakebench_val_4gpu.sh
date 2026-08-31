#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_PYTHON="${SERVER_PYTHON:-python}"
JOB_PYTHON="${JOB_PYTHON:-python}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the local Qwen3-VL-8B-Instruct directory}"
MODEL_NAME="${MODEL_NAME:-Qwen3-VL-8B-Instruct}"
DATA_JSON="${DATA_JSON:?Set DATA_JSON to MMFakeBench_val.json}"
IMAGE_ROOT="${IMAGE_ROOT:?Set IMAGE_ROOT to the MMFakeBench_val image directory}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs/mmfakebench_val_threshold_free}"
PORT_BASE="${PORT_BASE:-8000}"

mkdir -p "${OUTPUT_ROOT}/server_logs" "${OUTPUT_ROOT}/smoke"
LOG="${OUTPUT_ROOT}/supervisor.log"
touch "${LOG}"
exec >>"${LOG}" 2>&1

declare -a SERVER_PIDS=()
cleanup() {
  for pid in "${SERVER_PIDS[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

start_server() {
  local gpu="$1" port="$2"
  CUDA_VISIBLE_DEVICES="${gpu}" "${SERVER_PYTHON}" \
    -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" --served-model-name "${MODEL_NAME}" \
    --host 127.0.0.1 --port "${port}" --dtype bfloat16 \
    --max-model-len 8192 --gpu-memory-utilization 0.92 \
    --max-num-seqs 128 --enforce-eager --trust-remote-code \
    --no-enable-log-requests \
    >"${OUTPUT_ROOT}/server_logs/gpu${gpu}_port${port}.log" 2>&1 &
  SERVER_PIDS+=("$!")
  echo "[$(date '+%F %T %Z')] server_start gpu=${gpu} port=${port} pid=$!"
}

wait_server() {
  local port="$1" pid="$2" waited=0
  while ! curl -fsS "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      tail -100 "${OUTPUT_ROOT}/server_logs/"*"port${port}.log" || true
      return 1
    fi
    if (( waited >= 1800 )); then
      echo "server readiness timeout: port=${port}"
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
}

run_range() {
  local port="$1" start="$2" end="$3" output="$4"
  mkdir -p "${output}"
  "${JOB_PYTHON}" "${ROOT}/supplementary_experiments/threshold_free_e2e_pipeline.py" \
    --vals "${DATA_JSON}" --img_base_dir "${IMAGE_ROOT}" \
    --output_file "${output}/results" \
    --vllm_url "http://127.0.0.1:${port}/v1" \
    --vllm_model_name "${MODEL_NAME}" \
    --concurrency 32 --sample_concurrency 32 --no_shuffle \
    --task_start_index "${start}" --task_end_index "${end}" \
    --serper_cache "${ROOT}/cache/empty_serper_cache.jsonl" \
    --wiki_cache "${ROOT}/cache/empty_wiki_cache.jsonl" \
    --force_rerun >"${output}/stdout.log" 2>&1
}

"${JOB_PYTHON}" "${ROOT}/scripts/check_prompt_integrity.py"
for gpu in 0 1 2 3; do start_server "${gpu}" "$((PORT_BASE + gpu))"; done
for index in 0 1 2 3; do wait_server "$((PORT_BASE + index))" "${SERVER_PIDS[index]}"; done

run_range "${PORT_BASE}" 0 7 "${OUTPUT_ROOT}/smoke"
"${JOB_PYTHON}" -c "import json; p='${OUTPUT_ROOT}/smoke/results_records.jsonl'; r=[json.loads(x) for x in open(p) if x.strip()]; assert len(r)==8; assert all(x.get('pred_final') for x in r); print('smoke_verified', len(r))"

declare -a JOB_PIDS=()
for shard in 0 1 2 3; do
  start=$((shard * 250)); end=$((start + 249))
  run_range "$((PORT_BASE + shard))" "${start}" "${end}" "${OUTPUT_ROOT}/shard${shard}" &
  JOB_PIDS+=("$!")
done
failed=0
for pid in "${JOB_PIDS[@]}"; do
  if ! wait "${pid}"; then failed=1; fi
done
if (( failed != 0 )); then
  echo "A shard failed. Inspect ${OUTPUT_ROOT}/shard*/stdout.log"
  exit 1
fi

"${JOB_PYTHON}" "${ROOT}/scripts/merge_isolated_world_agent_full1000.py" \
  --input-root "${OUTPUT_ROOT}" --output-dir "${OUTPUT_ROOT}/merged"
echo "completed: ${OUTPUT_ROOT}/merged/metrics.json"
