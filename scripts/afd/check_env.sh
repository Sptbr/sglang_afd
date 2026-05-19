#!/usr/bin/env bash
# Check whether the active or requested conda env can run this checkout.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." >/dev/null 2>&1 && pwd)"
CONDA_SH="${CONDA_SH:-/home/fit/qianxueh/WORK/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${1:-${SGLANG_AFD_CONDA_ENV:-sglang_afd}}"

# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"

python - <<'PY'
import importlib.metadata as md
import importlib.util
import os
import sys

required = {
    "torch": "2.11.0",
    "transformers": "5.6.0",
    "flashinfer_python": "0.6.11.post1",
    "flashinfer_cubin": "0.6.11.post1",
    "sglang-kernel": "0.4.2.post1",
}

print("python", sys.executable)
print("sglang_spec", importlib.util.find_spec("sglang").origin)
print("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
print("NO_PROXY", os.environ.get("NO_PROXY", ""))

ok = True
for dist, expected in required.items():
    try:
        actual = md.version(dist)
    except md.PackageNotFoundError:
        actual = "<missing>"
        ok = False
    if actual != expected:
        ok = False
    print(f"{dist}: {actual} (expected {expected})")

if not ok:
    raise SystemExit(1)
PY
