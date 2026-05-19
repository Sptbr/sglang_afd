#!/usr/bin/env python3
"""Build a compact Qwen3 MoE parallelism comparison report.

Performance rows are read from non-profiled summaries. Communication times are
joined from matching Torch profiler summaries so profiler overhead does not
pollute throughput/latency.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


KEYS = {
    "Successful requests": "successful",
    "Benchmark duration (s)": "duration_s",
    "Request throughput (req/s)": "req_s",
    "Input token throughput (tok/s)": "input_tok_s",
    "Output token throughput (tok/s)": "output_tok_s",
    "Total token throughput (tok/s)": "total_tok_s",
    "Mean E2E Latency (ms)": "mean_e2e_ms",
    "Median E2E Latency (ms)": "p50_e2e_ms",
    "P90 E2E Latency (ms)": "p90_e2e_ms",
    "P99 E2E Latency (ms)": "p99_e2e_ms",
    "Mean TTFT (ms)": "ttft_mean_ms",
    "Mean TPOT (ms)": "tpot_mean_ms",
    "nccl_kernel_total_ms": "nccl_ms",
    "deepep_kernel_total_ms": "deepep_ms",
    "comm_kernel_total_ms": "comm_ms",
    "trace_files": "trace_files",
    "all_to_all_kernel_total_ms": "all_to_all_ms",
    "custom_allreduce_kernel_total_ms": "custom_allreduce_ms",
}


def parse_summary(path: Path) -> dict[str, str]:
    out: dict[str, str] = {"summary": str(path)}
    for line in path.read_text(errors="replace").splitlines():
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if key in KEYS:
            out[KEYS[key]] = val
        elif key in {"tp_size", "dp_size", "ep_size", "moe_a2a_backend"}:
            out[key] = val
        elif key == "extra_server_args":
            out["dp_attention"] = "yes" if "--enable-dp-attention" in val else "no"
        elif key == "GPU util avg/max":
            out["gpu_util"] = val
        elif key == "HBM used avg/max":
            out["hbm"] = val
        elif key == "torch_profile_dir":
            out["profile_dir"] = val
    if "gpu_util" not in out:
        m = re.search(
            r"GPU util avg/max=([^\n]+)",
            path.read_text(errors="replace"),
        )
        if m:
            out["gpu_util"] = m.group(1).strip()
    if "hbm" not in out:
        m = re.search(r"HBM used avg/max=([^\n]+)", path.read_text(errors="replace"))
        if m:
            out["hbm"] = m.group(1).strip()
    return out


def latest_summary(result_dir: Path, run_tag: str) -> Path | None:
    matches = sorted(result_dir.glob(f"qwen3_30b_a3b_{run_tag}_summary_*.txt"))
    return matches[-1] if matches else None


def f(row: dict[str, str], key: str, default: str = "-") -> str:
    return row.get(key, default)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, default=Path("benchmark/afd_moe/results"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cases = [
        ("TP-only", "tp_only_tp4_dp1_ep1", "tp_only_tprof_tp4_dp1_ep1"),
        ("TP+DeepEP", "tp_deepep_tp4_dp1_ep4", "tp_deepep_tprof_tp4_dp1_ep4"),
        (
            "DP Attention+DeepEP",
            "dpattn_deepep_tp4_dp4_ep4",
            "dpattn_deepep_tprof_tp4_dp4_ep4",
        ),
    ]

    rows = []
    for name, tag, profile_tag in cases:
        path = latest_summary(args.result_dir, tag)
        if path is None:
            rows.append({"name": name, "run_tag": tag, "successful": "missing"})
            continue
        row = parse_summary(path)
        profile_path = latest_summary(args.result_dir, profile_tag)
        if profile_path is not None:
            profile_row = parse_summary(profile_path)
            for key in [
                "nccl_ms",
                "deepep_ms",
                "all_to_all_ms",
                "custom_allreduce_ms",
                "comm_ms",
                "trace_files",
            ]:
                if key in profile_row:
                    row[key] = profile_row[key]
            row["profile_summary"] = str(profile_path)
        row["name"] = name
        row["run_tag"] = tag
        rows.append(row)

    baseline = next((r for r in rows if r["run_tag"] == "tp_only_tp4_dp1_ep1"), None)
    baseline_total = float(baseline["total_tok_s"]) if baseline and "total_tok_s" in baseline else 0.0

    lines = [
        "# Qwen3-30B-A3B MoE Parallelism Comparison",
        "",
        "Performance metrics come from non-profiled runs. Communication metrics come from matching Torch profiler runs.",
        "",
        "| config | TP | DP | EP | A2A | DP attn | ok | req/s | total tok/s | speedup vs TP-only | TTFT mean ms | TPOT mean ms | p50 ms | p90 ms | p99 ms | GPU util avg/max | HBM avg/max MiB | NCCL ms | DeepEP ms | all-to-all ms | custom allreduce ms | comm ms | trace files |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        total = float(row["total_tok_s"]) if "total_tok_s" in row else 0.0
        speedup = total / baseline_total if baseline_total > 0 and total > 0 else 0.0
        lines.append(
            "| "
            + " | ".join(
                [
                    row["name"],
                    f(row, "tp_size"),
                    f(row, "dp_size"),
                    f(row, "ep_size"),
                    f(row, "moe_a2a_backend"),
                    f(row, "dp_attention"),
                    f(row, "successful"),
                    f(row, "req_s"),
                    f(row, "total_tok_s"),
                    f"{speedup:.2f}x" if speedup else "-",
                    f(row, "ttft_mean_ms"),
                    f(row, "tpot_mean_ms"),
                    f(row, "p50_e2e_ms"),
                    f(row, "p90_e2e_ms"),
                    f(row, "p99_e2e_ms"),
                    f(row, "gpu_util"),
                    f(row, "hbm"),
                    f(row, "nccl_ms"),
                    f(row, "deepep_ms"),
                    f(row, "all_to_all_ms"),
                    f(row, "custom_allreduce_ms"),
                    f(row, "comm_ms"),
                    f(row, "trace_files"),
                ]
            )
            + " |"
        )

    lines.extend(["", "Files:"])
    for row in rows:
        lines.append(f"- {row['name']}: `{row.get('summary', 'missing')}`")
        if "profile_summary" in row:
            lines.append(f"- {row['name']} profiler: `{row['profile_summary']}`")

    args.output.write_text("\n".join(lines) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
