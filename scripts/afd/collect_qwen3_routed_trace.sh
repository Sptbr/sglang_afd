#!/usr/bin/env bash
# Start a Qwen3-30B-A3B SGLang server and collect routed-expert trace JSONL
# for AF-disaggregation-simulation experiment1.
#
# This script uses GPUs. Run it inside an allocation/interactively on a GPU node.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." >/dev/null 2>&1 && pwd)"
SIM_ROOT="${SIM_ROOT:-$(cd -- "${REPO_ROOT}/../AF-disaggregation-simulation" >/dev/null 2>&1 && pwd)}"

CONDA_SH="${CONDA_SH:-/home/fit/qianxueh/WORK/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-sglang}"
MODEL_PATH="${MODEL_PATH:-/home/fit/qianxueh/WORK/alchem/yys/models/qwen/Qwen3-30B-A3B}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30801}"
TP_SIZE="${TP_SIZE:-4}"
DP_SIZE="${DP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.82}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
PROMPTS="${PROMPTS:-${SIM_ROOT}/traces/qwen3_trace_prompts.jsonl}"
OUTPUT="${OUTPUT:-${SIM_ROOT}/traces/qwen3_routed_experts.jsonl}"
LIMIT="${LIMIT:-128}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
SERVER_LOG="${SERVER_LOG:-${REPO_ROOT}/benchmark/afd_moe/logs/qwen3_trace_server_$(date +%Y%m%d_%H%M%S).log}"

mkdir -p "$(dirname "${SERVER_LOG}")" "$(dirname "${OUTPUT}")"

# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

export PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="${SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK:-1}"
export SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"

cleanup() {
  local pid="${SERVER_PID:-}"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1; then
    kill "${pid}" >/dev/null 2>&1 || true
    wait "${pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [[ ! -f "${PROMPTS}" ]]; then
  python - <<PY
from pathlib import Path
import json
path = Path("${PROMPTS}")
path.parent.mkdir(parents=True, exist_ok=True)
prompts = [
    "Explain the role of expert parallelism in sparse mixture-of-experts inference.",
    "Summarize the benefits and costs of disaggregating attention and FFN execution.",
    "Describe how a router chooses top-k experts for each token in a MoE model.",
    "Write a short technical paragraph about batching requests from different layers.",
]
with path.open("w", encoding="utf-8") as f:
    for i in range(int("${LIMIT}")):
        f.write(json.dumps({"prompt": prompts[i % len(prompts)] + f" Case {i}."}, ensure_ascii=False) + "\\n")
print(path)
PY
fi

python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --tokenizer-path "${TOKENIZER_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tp-size "${TP_SIZE}" \
  --dp-size "${DP_SIZE}" \
  --ep-size "${EP_SIZE}" \
  --dtype bfloat16 \
  --mem-fraction-static "${MEM_FRACTION_STATIC}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --attention-backend "${ATTENTION_BACKEND:-triton}" \
  --sampling-backend "${SAMPLING_BACKEND:-pytorch}" \
  --moe-runner-backend "${MOE_RUNNER_BACKEND:-triton}" \
  --moe-a2a-backend "${MOE_A2A_BACKEND:-none}" \
  --enable-return-routed-experts \
  ${EXTRA_SERVER_ARGS:-} \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

python - <<PY
import os, sys, time, requests
url = "http://${HOST}:${PORT}/v1/models"
deadline = time.time() + int("${READY_TIMEOUT}")
while time.time() < deadline:
    if not os.path.exists("/proc/${SERVER_PID}"):
        print("server exited before ready; see ${SERVER_LOG}", file=sys.stderr)
        sys.exit(2)
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            print("server_ready")
            sys.exit(0)
    except Exception:
        pass
    time.sleep(3)
print("server not ready; see ${SERVER_LOG}", file=sys.stderr)
sys.exit(1)
PY

python "${SIM_ROOT}/collect_sglang_routed_trace.py" \
  --url "http://${HOST}:${PORT}" \
  --prompts "${PROMPTS}" \
  --num-layers 48 \
  --top-k 8 \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --limit "${LIMIT}" \
  --output "${OUTPUT}"

echo "trace=${OUTPUT}"
echo "server_log=${SERVER_LOG}"
