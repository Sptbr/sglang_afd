#!/usr/bin/env bash
# Create an isolated editable SGLang environment for AFD experiments.
#
# Usage:
#   scripts/afd/create_dev_env.sh [env_name]
#
# This intentionally creates a separate env instead of repointing existing
# editable installs that may belong to other experiments.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." >/dev/null 2>&1 && pwd)"
CONDA_SH="${CONDA_SH:-/home/fit/qianxueh/WORK/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${1:-${SGLANG_AFD_CONDA_ENV:-sglang_afd}}"
PYTHON_VERSION="${SGLANG_AFD_PYTHON_VERSION:-3.12}"
INSTALL_EXTRAS="${SGLANG_AFD_INSTALL_EXTRAS:-}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/ram/tmp/${USER:-qianxueh}/uv-cache-sglang-afd}"

if [[ ! -f "${CONDA_SH}" ]]; then
  echo "Cannot find conda.sh at ${CONDA_SH}."
  echo "Set CONDA_SH=/path/to/conda.sh and rerun."
  exit 1
fi

# shellcheck disable=SC1090
source "${CONDA_SH}"

if ! conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV}"; then
  conda create -y -n "${CONDA_ENV}" "python=${PYTHON_VERSION}"
fi

conda activate "${CONDA_ENV}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export UV_CACHE_DIR
mkdir -p "${UV_CACHE_DIR}"
python -m pip install --upgrade pip uv
if ! command -v rustc >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
  conda install -y -c conda-forge rust
fi
if [[ -n "${INSTALL_EXTRAS}" ]]; then
  uv pip install -e "${REPO_ROOT}/python[${INSTALL_EXTRAS}]"
else
  uv pip install -e "${REPO_ROOT}/python"
fi

echo "Created ${CONDA_ENV}."
echo "Use: source ${REPO_ROOT}/scripts/afd/activate_env.sh ${CONDA_ENV}"
