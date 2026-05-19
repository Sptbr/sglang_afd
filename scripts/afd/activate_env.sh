#!/usr/bin/env bash
# Source this file before running AFD/SGLang experiments:
#   source scripts/afd/activate_env.sh [conda_env]

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "This script must be sourced so it can update your current shell:"
  echo "  source scripts/afd/activate_env.sh [conda_env]"
  exit 1
fi

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." >/dev/null 2>&1 && pwd)"
CONDA_SH="${CONDA_SH:-/home/fit/qianxueh/WORK/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${1:-${SGLANG_AFD_CONDA_ENV:-sglang}}"

if [[ ! -f "${CONDA_SH}" ]]; then
  echo "Cannot find conda.sh at ${CONDA_SH}."
  echo "Set CONDA_SH=/path/to/conda.sh and source this script again."
  return 1
fi

# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

export SGLANG_AFD_REPO_ROOT="${REPO_ROOT}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
case ":${PYTHONPATH:-}:" in
  *":${REPO_ROOT}/python:"*) ;;
  *) export PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac

python - <<'PY'
import importlib.util

spec = importlib.util.find_spec("sglang")
print(f"Activated SGLang from: {spec.origin if spec else '<not found>'}")
PY
