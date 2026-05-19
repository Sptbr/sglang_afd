#!/usr/bin/env bash
# Run one SGLang MoE baseline inside an existing Slurm allocation.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." >/dev/null 2>&1 && pwd)"
CONDA_SH="${CONDA_SH:-/home/fit/qianxueh/WORK/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-sglang}"
MODEL_PATH="${MODEL_PATH:-/home/fit/qianxueh/WORK/alchem/yys/models/qwen/Qwen1.5-MoE-A2.7B-Chat}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30123}"
TP_SIZE="${TP_SIZE:-8}"
EP_SIZE="${EP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-1}"
RESULT_DIR="${RESULT_DIR:-${REPO_ROOT}/benchmark/afd_moe/results}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/benchmark/afd_moe/logs}"

mkdir -p "${RESULT_DIR}" "${LOG_DIR}"

TS="$(date +%Y%m%d_%H%M%S)"
MODEL_TAG="${MODEL_TAG:-$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]' | tr -cs '[:alnum:]' '_')}"
RUN_TAG="${RUN_TAG:-tp${TP_SIZE}_dp${DP_SIZE}_ep${EP_SIZE}}"
SERVER_LOG="${LOG_DIR}/${MODEL_TAG}_${RUN_TAG}_server_${TS}.log"
SMOKE_LOG="${LOG_DIR}/${MODEL_TAG}_${RUN_TAG}_smoke_${TS}.log"
BENCH_LOG="${LOG_DIR}/${MODEL_TAG}_${RUN_TAG}_bench_${TS}.log"
GPU_LOG="${LOG_DIR}/${MODEL_TAG}_${RUN_TAG}_gpu_${TS}.csv"
SUMMARY_FILE="${RESULT_DIR}/${MODEL_TAG}_${RUN_TAG}_summary_${TS}.txt"
RESULT_FILE="${RESULT_DIR}/${MODEL_TAG}_${RUN_TAG}_${TS}.jsonl"
PROFILE_DIR="${PROFILE_DIR:-${RESULT_DIR}/profiles/${MODEL_TAG}_${RUN_TAG}_${TS}}"
NSYS_OUTPUT="${NSYS_OUTPUT:-${PROFILE_DIR}/server}"
NSYS_BIN="${NSYS_BIN:-/usr/local/cuda-12.4/bin/nsys}"

# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
export PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export SGLANG_TORCH_PROFILER_DIR="${SGLANG_TORCH_PROFILER_DIR:-${PROFILE_DIR}/torch}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
mkdir -p "${PROFILE_DIR}" "${SGLANG_TORCH_PROFILER_DIR}"

echo "node=$(hostname)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
python - <<'PY'
import importlib.util
print("sglang=", importlib.util.find_spec("sglang").origin)
print("torch=", importlib.util.find_spec("torch").origin)
PY

cleanup() {
  local sampler_pid="${GPU_SAMPLER_PID:-}"
  if [[ -n "${sampler_pid}" ]] && kill -0 "${sampler_pid}" >/dev/null 2>&1; then
    kill "${sampler_pid}" >/dev/null 2>&1 || true
    wait "${sampler_pid}" >/dev/null 2>&1 || true
  fi
  local pid="${SERVER_PID:-}"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1; then
    kill "${pid}" >/dev/null 2>&1 || true
    wait "${pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

stop_server() {
  local pid="${SERVER_PID:-}"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1; then
    kill "${pid}" >/dev/null 2>&1 || true
    wait "${pid}" >/dev/null 2>&1 || true
  fi
}

SERVER_CMD=(
python -m sglang.launch_server
  --model-path "${MODEL_PATH}" \
  --tokenizer-path "${TOKENIZER_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tp-size "${TP_SIZE}" \
  --dp-size "${DP_SIZE}" \
  --ep-size "${EP_SIZE}" \
  --dtype bfloat16 \
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.82}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS:-128}" \
  --attention-backend "${ATTENTION_BACKEND:-triton}" \
  --sampling-backend "${SAMPLING_BACKEND:-pytorch}" \
  --moe-runner-backend "${MOE_RUNNER_BACKEND:-triton}" \
  --moe-a2a-backend "${MOE_A2A_BACKEND:-none}"
)
if [[ -n "${EXTRA_SERVER_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  SERVER_CMD+=(${EXTRA_SERVER_ARGS})
fi

if [[ "${NSYS_PROFILE:-0}" == "1" ]]; then
  SERVER_CMD=(
    "${NSYS_BIN}" profile
    --trace=cuda,nvtx,osrt
    --sample=none
    --capture-range=cudaProfilerApi
    --capture-range-end=stop
    --force-overwrite=true
    --output="${NSYS_OUTPUT}"
    "${SERVER_CMD[@]}"
  )
fi

"${SERVER_CMD[@]}" >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

echo "server_pid=${SERVER_PID}"
echo "server_log=${SERVER_LOG}"

python - <<PY
import sys, time
import requests

url = "http://${HOST}:${PORT}/v1/models"
deadline = time.time() + int("${READY_TIMEOUT:-900}")
last = None
while time.time() < deadline:
    if "${SERVER_PID}" and not __import__("os").path.exists(f"/proc/${SERVER_PID}"):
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

(
  echo "timestamp,index,utilization.gpu,memory.used,memory.total"
  while kill -0 "${SERVER_PID}" >/dev/null 2>&1; do
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
      --format=csv,noheader,nounits
    sleep "${GPU_SAMPLE_INTERVAL:-1}"
  done
) >"${GPU_LOG}" 2>/dev/null &
GPU_SAMPLER_PID=$!

BENCH_CMD=(
python -m sglang.bench_serving
  --backend sglang
  --host "${HOST}"
  --port "${PORT}"
  --model "${MODEL_PATH}"
  --tokenizer "${TOKENIZER_PATH}"
  --dataset-name random
  --num-prompts "${NUM_PROMPTS:-256}"
  --random-input-len "${RANDOM_INPUT_LEN:-1024}"
  --random-output-len "${RANDOM_OUTPUT_LEN:-256}"
  --random-range-ratio "${RANDOM_RANGE_RATIO:-0.5}"
  --request-rate "${REQUEST_RATE:-inf}"
  --max-concurrency "${MAX_CONCURRENCY:-128}"
  --output-file "${RESULT_FILE}"
  --output-details
)
if [[ -n "${BENCH_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  BENCH_CMD+=(${BENCH_EXTRA_ARGS})
fi
if [[ "${NSYS_PROFILE:-0}" == "1" ]]; then
  BENCH_CMD+=(
    --profile
    --profile-activities CUDA_PROFILER
    --profile-num-steps "${PROFILE_NUM_STEPS:-256}"
    --profile-output-dir "${SGLANG_TORCH_PROFILER_DIR}"
    --profile-prefix "${RUN_TAG}"
  )
elif [[ "${TORCH_PROFILE:-0}" == "1" ]]; then
  BENCH_CMD+=(
    --profile
    --profile-activities GPU
    --profile-num-steps "${PROFILE_NUM_STEPS:-80}"
    --profile-output-dir "${SGLANG_TORCH_PROFILER_DIR}"
    --profile-prefix "${RUN_TAG}"
  )
fi

"${BENCH_CMD[@]}" >"${BENCH_LOG}" 2>&1

if [[ -n "${GPU_SAMPLER_PID:-}" ]] && kill -0 "${GPU_SAMPLER_PID}" >/dev/null 2>&1; then
  kill "${GPU_SAMPLER_PID}" >/dev/null 2>&1 || true
  wait "${GPU_SAMPLER_PID}" >/dev/null 2>&1 || true
fi
if [[ "${NSYS_PROFILE:-0}" == "1" ]]; then
  stop_server
fi
if [[ "${TORCH_PROFILE:-0}" == "1" ]]; then
  python "${REPO_ROOT}/scripts/afd/summarize_torch_comm.py" \
    "${SGLANG_TORCH_PROFILER_DIR}" --csv "${PROFILE_DIR}/torch_comm_kernels.csv" \
    >"${PROFILE_DIR}/torch_comm_summary.txt" || true
fi

echo "smoke_log=${SMOKE_LOG}"
echo "bench_log=${BENCH_LOG}"
echo "result_file=${RESULT_FILE}"
echo "gpu_log=${GPU_LOG}"
echo "summary_file=${SUMMARY_FILE}"
echo "profile_dir=${PROFILE_DIR}"
if [[ "${NSYS_PROFILE:-0}" == "1" ]]; then
  echo "nsys_output=${NSYS_OUTPUT}.nsys-rep"
  if [[ -f "${NSYS_OUTPUT}.nsys-rep" ]]; then
    "${NSYS_BIN}" export --type sqlite --force-overwrite=true \
      --output="${NSYS_OUTPUT}.sqlite" "${NSYS_OUTPUT}.nsys-rep" >/dev/null 2>&1 || true
    if [[ -f "${NSYS_OUTPUT}.sqlite" ]]; then
      python "${REPO_ROOT}/scripts/afd/summarize_nsys_comm.py" \
        "${NSYS_OUTPUT}.sqlite" --csv "${PROFILE_DIR}/comm_kernels.csv" \
        >"${PROFILE_DIR}/comm_summary.txt" || true
      echo "nsys_sqlite=${NSYS_OUTPUT}.sqlite"
      echo "comm_summary=${PROFILE_DIR}/comm_summary.txt"
      echo "comm_kernels_csv=${PROFILE_DIR}/comm_kernels.csv"
    fi
  fi
fi
if [[ "${TORCH_PROFILE:-0}" == "1" ]]; then
  echo "torch_profile_dir=${SGLANG_TORCH_PROFILER_DIR}"
  echo "torch_comm_summary=${PROFILE_DIR}/torch_comm_summary.txt"
  echo "torch_comm_kernels_csv=${PROFILE_DIR}/torch_comm_kernels.csv"
fi
{
  echo "model=${MODEL_PATH}"
  echo "run_tag=${RUN_TAG}"
  echo "tp_size=${TP_SIZE}"
  echo "dp_size=${DP_SIZE}"
  echo "ep_size=${EP_SIZE}"
  echo "moe_a2a_backend=${MOE_A2A_BACKEND:-none}"
  echo "extra_server_args=${EXTRA_SERVER_ARGS:-}"
  echo "bench_extra_args=${BENCH_EXTRA_ARGS:-}"
  echo "profile_dir=${PROFILE_DIR}"
  if [[ "${NSYS_PROFILE:-0}" == "1" ]]; then
    echo "nsys_output=${NSYS_OUTPUT}.nsys-rep"
    echo "nsys_sqlite=${NSYS_OUTPUT}.sqlite"
    echo "comm_summary=${PROFILE_DIR}/comm_summary.txt"
    if [[ -f "${PROFILE_DIR}/comm_summary.txt" ]]; then
      cat "${PROFILE_DIR}/comm_summary.txt"
    fi
  fi
  if [[ "${TORCH_PROFILE:-0}" == "1" ]]; then
    echo "torch_profile_dir=${SGLANG_TORCH_PROFILER_DIR}"
    echo "torch_comm_summary=${PROFILE_DIR}/torch_comm_summary.txt"
    if [[ -f "${PROFILE_DIR}/torch_comm_summary.txt" ]]; then
      cat "${PROFILE_DIR}/torch_comm_summary.txt"
    fi
  fi
  awk -F: '
    /Successful requests|Benchmark duration|Request throughput|Input token throughput|Output token throughput|Peak output token throughput|Total token throughput|Mean E2E Latency|Median E2E Latency|P90 E2E Latency|P99 E2E Latency|Mean TTFT|Median TTFT|P99 TTFT|Mean TPOT|Median TPOT|P99 TPOT/ {
      key=$1; sub(/^[[:space:]]+/, "", key); sub(/[[:space:]]+$/, "", key);
      val=$2; sub(/^[[:space:]]+/, "", val); sub(/[[:space:]]+$/, "", val);
      print key "=" val
    }
  ' "${BENCH_LOG}"
  awk -F, '
    NR > 1 {
      util=$3 + 0; used=$4 + 0; total=$5 + 0;
      n++;
      util_sum += util;
      used_sum += used;
      if (util > util_max) util_max = util;
      if (used > used_max) used_max = used;
      total_last = total;
    }
    END {
      if (n > 0) {
        printf("GPU util avg/max=%.2f/%d %%\n", util_sum / n, util_max);
        printf("HBM used avg/max=%.2f/%d MiB\n", used_sum / n, used_max);
        printf("HBM total per GPU=%d MiB\n", total_last);
      }
    }
  ' "${GPU_LOG}"
  if grep -Ei "deepep|nccl|all[_ -]?reduce|all[_ -]?to[_ -]?all|dispatch|combine" "${SERVER_LOG}" >/dev/null 2>&1; then
    echo "communication_log_lines_present=yes"
  else
    echo "communication_log_lines_present=no"
  fi
} >"${SUMMARY_FILE}"
tail -n 80 "${BENCH_LOG}"
