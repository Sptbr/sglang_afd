#!/usr/bin/env bash
# Launch or benchmark the standard SGLang MoE baseline used by AFD experiments.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." >/dev/null 2>&1 && pwd)"

MODE="${1:-help}"
MODEL_PATH="${MODEL_PATH:-/WORK/PUBLIC/qianxueh_work/alchem/yys/models/qwen/Qwen1.5-MoE-A2.7B-Chat}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
TP_SIZE="${TP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
DTYPE="${DTYPE:-bfloat16}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.82}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-triton}"
SAMPLING_BACKEND="${SAMPLING_BACKEND:-pytorch}"
MOE_RUNNER_BACKEND="${MOE_RUNNER_BACKEND:-triton}"
MOE_A2A_BACKEND="${MOE_A2A_BACKEND:-none}"
RESULT_DIR="${RESULT_DIR:-${REPO_ROOT}/benchmark/afd_moe/results}"

export PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"

usage() {
  cat <<'EOF'
Usage:
  scripts/afd/run_moe_baseline.sh serve
  scripts/afd/run_moe_baseline.sh bench
  scripts/afd/run_moe_baseline.sh smoke

Common environment overrides:
  MODEL_PATH=/path/to/model
  TOKENIZER_PATH=/path/to/tokenizer
  TP_SIZE=1 EP_SIZE=1 PORT=30000
  REQUEST_RATE=inf NUM_PROMPTS=256 RANDOM_INPUT_LEN=1024 RANDOM_OUTPUT_LEN=256

Recommended first baseline:
  MODEL_PATH=/WORK/PUBLIC/qianxueh_work/alchem/yys/models/qwen/Qwen1.5-MoE-A2.7B-Chat
EOF
}

print_loaded_sglang() {
  python - <<'PY'
import importlib.util

spec = importlib.util.find_spec("sglang")
print(f"SGLang module: {spec.origin if spec else '<not found>'}")
PY
}

serve() {
  print_loaded_sglang
  exec python -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --tokenizer-path "${TOKENIZER_PATH}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tp-size "${TP_SIZE}" \
    --ep-size "${EP_SIZE}" \
    --dtype "${DTYPE}" \
    --mem-fraction-static "${MEM_FRACTION_STATIC}" \
    --max-running-requests "${MAX_RUNNING_REQUESTS}" \
    --attention-backend "${ATTENTION_BACKEND}" \
    --sampling-backend "${SAMPLING_BACKEND}" \
    --moe-runner-backend "${MOE_RUNNER_BACKEND}" \
    --moe-a2a-backend "${MOE_A2A_BACKEND}" \
    ${EXTRA_SERVER_ARGS:-}
}

bench() {
  mkdir -p "${RESULT_DIR}"
  local ts
  ts="$(date +%Y%m%d_%H%M%S)"
  local output_file="${OUTPUT_FILE:-${RESULT_DIR}/qwen15_moe_sglang_baseline_${ts}.jsonl}"
  print_loaded_sglang
  python -m sglang.bench_serving \
    --backend sglang \
    --host "${HOST}" \
    --port "${PORT}" \
    --model "${MODEL_PATH}" \
    --tokenizer "${TOKENIZER_PATH}" \
    --dataset-name random \
    --num-prompts "${NUM_PROMPTS:-256}" \
    --random-input-len "${RANDOM_INPUT_LEN:-1024}" \
    --random-output-len "${RANDOM_OUTPUT_LEN:-256}" \
    --random-range-ratio "${RANDOM_RANGE_RATIO:-0.5}" \
    --request-rate "${REQUEST_RATE:-inf}" \
    --max-concurrency "${MAX_CONCURRENCY:-64}" \
    --output-file "${output_file}" \
    --output-details \
    ${EXTRA_BENCH_ARGS:-}
  echo "Wrote ${output_file}"
}

smoke() {
  print_loaded_sglang
  python -m sglang.bench_serving \
    --backend sglang \
    --host "${HOST}" \
    --port "${PORT}" \
    --model "${MODEL_PATH}" \
    --tokenizer "${TOKENIZER_PATH}" \
    --dataset-name random \
    --num-prompts 4 \
    --random-input-len 32 \
    --random-output-len 16 \
    --random-range-ratio 0 \
    --request-rate inf \
    --output-details
}

case "${MODE}" in
  serve) serve ;;
  bench) bench ;;
  smoke) smoke ;;
  help|-h|--help) usage ;;
  *)
    echo "Unknown mode: ${MODE}" >&2
    usage >&2
    exit 2
    ;;
esac
