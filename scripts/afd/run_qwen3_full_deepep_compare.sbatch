#!/usr/bin/env bash
# Run clean Qwen3 MoE comparison:
#   1. TP-only
#   2. TP + DeepEP
#   3. DP Attention + DeepEP
#
# Each case is run twice: a non-profiled performance run and a Torch profiler
# run for NCCL/DeepEP communication timing.

#SBATCH --job-name=qwen3-afd-full
#SBATCH --partition=h01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00
#SBATCH --output=benchmark/afd_moe/logs/qwen3_afd_full_compare_%j.out
#SBATCH --error=benchmark/afd_moe/logs/qwen3_afd_full_compare_%j.err

set -euo pipefail

cd /WORK/PUBLIC/qianxueh_work/alchem/yys/AFD2026/sglang_afd

SITE=/home/fit/qianxueh/WORK/miniconda3/envs/sglang/lib/python3.12/site-packages
export LD_LIBRARY_PATH="${SITE}/torch/lib:${SITE}/tvm_ffi/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvshmem/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cuda_nvrtc/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cu13/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export CONDA_ENV="${CONDA_ENV:-sglang}"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="${SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK:-1}"
export MODEL_PATH="${MODEL_PATH:-/home/fit/qianxueh/WORK/alchem/yys/models/qwen/Qwen3-30B-A3B}"
export MODEL_TAG="${MODEL_TAG:-qwen3_30b_a3b}"
export HOST="${HOST:-127.0.0.1}"
export NUM_PROMPTS="${NUM_PROMPTS:-16}"
export RANDOM_INPUT_LEN="${RANDOM_INPUT_LEN:-1024}"
export RANDOM_OUTPUT_LEN="${RANDOM_OUTPUT_LEN:-256}"
export RANDOM_RANGE_RATIO="${RANDOM_RANGE_RATIO:-0.5}"
export REQUEST_RATE="${REQUEST_RATE:-inf}"
export MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
export MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
export MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.82}"
export READY_TIMEOUT="${READY_TIMEOUT:-900}"
export GPU_SAMPLE_INTERVAL="${GPU_SAMPLE_INTERVAL:-1}"
export PROFILE_NUM_STEPS="${PROFILE_NUM_STEPS:-80}"
export SGLANG_PROFILE_WITH_STACK=false
export SGLANG_PROFILE_RECORD_SHAPES=false
export NSYS_PROFILE=0

run_case() {
  local run_tag="$1"
  local port="$2"
  local tp="$3"
  local dp="$4"
  local ep="$5"
  local a2a="$6"
  local runner="$7"
  local profile="$8"
  local extra="$9"

  export RUN_TAG="${run_tag}"
  export PORT="${port}"
  export TP_SIZE="${tp}"
  export DP_SIZE="${dp}"
  export EP_SIZE="${ep}"
  export MOE_A2A_BACKEND="${a2a}"
  export MOE_RUNNER_BACKEND="${runner}"
  export TORCH_PROFILE="${profile}"
  export EXTRA_SERVER_ARGS="--disable-cuda-graph --disable-piecewise-cuda-graph ${extra}"
  if [[ "${a2a}" == "deepep" && "${runner}" == "deep_gemm" ]]; then
    export SGLANG_DEEPEP_BF16_DISPATCH=1
  else
    unset SGLANG_DEEPEP_BF16_DISPATCH
  fi

  echo "===== ${RUN_TAG} start $(date) ====="
  if scripts/afd/run_slurm_moe_baseline_once.sh; then
    echo "===== ${RUN_TAG} done $(date) ====="
  else
    echo "===== ${RUN_TAG} failed $(date) ====="
    return 1
  fi
}

hostname
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.used --format=csv,noheader,nounits
/home/fit/qianxueh/WORK/miniconda3/envs/sglang/bin/python - <<'PY'
import importlib.metadata as m
for p in ["deep_ep", "sgl-deep-gemm", "torch", "sglang-kernel"]:
    try:
        print(f"{p}=={m.version(p)}")
    except Exception as exc:
        print(f"{p}: {exc}")
PY

# Non-profiled performance runs.
run_case "tp_only_tp4_dp1_ep1" 30701 4 1 1 none triton 0 ""
run_case "tp_deepep_tp4_dp1_ep4" 30702 4 1 4 deepep deep_gemm 0 "--deepep-mode normal"
run_case "dpattn_deepep_tp4_dp4_ep4" 30703 4 4 4 deepep deep_gemm 0 "--enable-dp-attention --deepep-mode normal"

# Torch profiler communication runs.
run_case "tp_only_tprof_tp4_dp1_ep1" 30711 4 1 1 none triton 1 ""
run_case "tp_deepep_tprof_tp4_dp1_ep4" 30712 4 1 4 deepep deep_gemm 1 "--deepep-mode normal"
run_case "dpattn_deepep_tprof_tp4_dp4_ep4" 30713 4 4 4 deepep deep_gemm 1 "--enable-dp-attention --deepep-mode normal"

python scripts/afd/build_qwen3_compare_report.py \
  --result-dir benchmark/afd_moe/results \
  --output benchmark/afd_moe/results/qwen3_moe_parallel_compare_latest.md

echo "all cases completed $(date)"
