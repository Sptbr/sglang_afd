#!/usr/bin/env bash
# Remove generated MoE benchmark outputs while preserving source/docs.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." >/dev/null 2>&1 && pwd)"
BENCH_DIR="${REPO_ROOT}/benchmark/afd_moe"

rm -rf "${BENCH_DIR}/logs" "${BENCH_DIR}/results"
mkdir -p "${BENCH_DIR}/logs" "${BENCH_DIR}/results"

echo "cleaned ${BENCH_DIR}/logs and ${BENCH_DIR}/results"
