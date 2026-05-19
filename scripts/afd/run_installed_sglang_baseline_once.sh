#!/usr/bin/env bash
# Run the baseline with the SGLang package already installed in the conda env.
# This is a fallback for measuring a standard baseline when the checkout under
# development cannot start yet.

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." >/dev/null 2>&1 && pwd)"
CONDA_SH="${CONDA_SH:-/home/fit/qianxueh/WORK/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-sglang}"
MODEL_PATH="${MODEL_PATH:-/home/fit/qianxueh/WORK/alchem/yys/models/qwen/Qwen1.5-MoE-A2.7B-Chat}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30124}"
TP_SIZE="${TP_SIZE:-8}"
EP_SIZE="${EP_SIZE:-1}"
RESULT_DIR="${RESULT_DIR:-${REPO_ROOT}/benchmark/afd_moe/results}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/benchmark/afd_moe/logs}"

mkdir -p "${RESULT_DIR}" "${LOG_DIR}"

TS="$(date +%Y%m%d_%H%M%S)"
SERVER_LOG="${LOG_DIR}/installed_server_tp${TP_SIZE}_ep${EP_SIZE}_${TS}.log"
SMOKE_LOG="${LOG_DIR}/installed_smoke_tp${TP_SIZE}_ep${EP_SIZE}_${TS}.log"
BENCH_LOG="${LOG_DIR}/installed_bench_tp${TP_SIZE}_ep${EP_SIZE}_${TS}.log"
RESULT_FILE="${RESULT_DIR}/installed_qwen15_moe_tp${TP_SIZE}_ep${EP_SIZE}_${TS}.jsonl"

# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
unset PYTHONPATH
export TOKENIZERS_PARALLELISM=false
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"

echo "node=$(hostname)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
python - <<'PY'
import importlib.util
import sglang
print("sglang=", sglang.__file__, getattr(sglang, "__version__", "unknown"))
print("torch=", importlib.util.find_spec("torch").origin)
PY

cleanup() {
  local pid="${SERVER_PID:-}"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1; then
    kill "${pid}" >/dev/null 2>&1 || true
    wait "${pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --tokenizer-path "${TOKENIZER_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tp-size "${TP_SIZE}" \
  --ep-size "${EP_SIZE}" \
  --dtype bfloat16 \
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.75}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS:-64}" \
  --attention-backend "${ATTENTION_BACKEND:-triton}" \
  --sampling-backend "${SAMPLING_BACKEND:-pytorch}" \
  --moe-runner-backend "${MOE_RUNNER_BACKEND:-triton}" \
  --moe-a2a-backend "${MOE_A2A_BACKEND:-none}" \
  ${EXTRA_SERVER_ARGS:-} \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
echo "server_pid=${SERVER_PID}"
echo "server_log=${SERVER_LOG}"

python - <<PY
import os, sys, time
import requests

url = "http://${HOST}:${PORT}/v1/models"
deadline = time.time() + int("${READY_TIMEOUT:-900}")
last = None
while time.time() < deadline:
    if not os.path.exists(f"/proc/${SERVER_PID}"):
        print("server process exited before ready", file=sys.stderr)
        sys.exit(2)
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            print("server_ready", r.text[:200])
            sys.exit(0)
        last = f"status={r.status_code} text={r.text[:200]}"
    except Exception as exc:
        last = repr(exc)
    time.sleep(3)
print(f"server not ready: {last}", file=sys.stderr)
sys.exit(1)
PY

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
  --output-details \
  >"${SMOKE_LOG}" 2>&1

python -m sglang.bench_serving \
  --backend sglang \
  --host "${HOST}" \
  --port "${PORT}" \
  --model "${MODEL_PATH}" \
  --tokenizer "${TOKENIZER_PATH}" \
  --dataset-name random \
  --num-prompts "${NUM_PROMPTS:-128}" \
  --random-input-len "${RANDOM_INPUT_LEN:-1024}" \
  --random-output-len "${RANDOM_OUTPUT_LEN:-256}" \
  --random-range-ratio "${RANDOM_RANGE_RATIO:-0.5}" \
  --request-rate "${REQUEST_RATE:-inf}" \
  --max-concurrency "${MAX_CONCURRENCY:-64}" \
  --output-file "${RESULT_FILE}" \
  --output-details \
  >"${BENCH_LOG}" 2>&1

echo "smoke_log=${SMOKE_LOG}"
echo "bench_log=${BENCH_LOG}"
echo "result_file=${RESULT_FILE}"
tail -n 80 "${BENCH_LOG}"
