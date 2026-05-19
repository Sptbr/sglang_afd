#!/usr/bin/env python3
"""Summarize communication kernels from PyTorch profiler Chrome traces."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from typing import Any


COMM_RE = re.compile(
    r"(nccl|deep[_-]?ep|deepep|all[_-]?to[_-]?all|all[_-]?reduce|dispatch|combine)",
    re.IGNORECASE,
)


def _load_json(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    with path.open() as f:
        return json.load(f)


def summarize(paths: list[Path]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], dict[str, object]] = {}
    for path in paths:
        data = _load_json(path)
        for event in data.get("traceEvents", []):
            if not isinstance(event, dict):
                continue
            name = str(event.get("name", ""))
            if not name or not COMM_RE.search(name):
                continue
            dur_us = float(event.get("dur") or 0.0)
            if dur_us <= 0:
                continue
            lname = name.lower()
            if "nccl" in lname:
                category = "nccl"
            elif "deepep" in lname or "deep_ep" in lname or "deep-ep" in lname:
                category = "deepep"
            elif "all_to_all" in lname or "all-to-all" in lname:
                category = "all_to_all"
            elif "all_reduce" in lname or "all-reduce" in lname:
                category = "custom_allreduce"
            elif "dispatch" in lname or "combine" in lname:
                category = "dispatch_combine"
            else:
                category = "other_comm"
            key = (category, name)
            row = grouped.setdefault(
                key,
                {
                    "category": category,
                    "kernel": name,
                    "calls": 0,
                    "total_ms": 0.0,
                    "avg_us": 0.0,
                    "max_us": 0.0,
                },
            )
            row["calls"] = int(row["calls"]) + 1
            row["total_ms"] = float(row["total_ms"]) + dur_us / 1000.0
            row["max_us"] = max(float(row["max_us"]), dur_us)

    rows = list(grouped.values())
    for row in rows:
        calls = int(row["calls"])
        row["avg_us"] = float(row["total_ms"]) * 1000.0 / calls if calls else 0.0
    rows.sort(key=lambda r: float(r["total_ms"]), reverse=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()

    trace_paths: list[Path] = []
    for path in args.paths:
        if path.is_dir():
            trace_paths.extend(path.rglob("*.trace.json"))
            trace_paths.extend(path.rglob("*.trace.json.gz"))
        else:
            trace_paths.append(path)
    trace_paths = sorted(set(trace_paths))

    rows = summarize(trace_paths)
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["category", "kernel", "calls", "total_ms", "avg_us", "max_us"],
            )
            writer.writeheader()
            writer.writerows(rows)

    totals: dict[str, float] = {}
    for row in rows:
        totals[row["category"]] = totals.get(row["category"], 0.0) + float(
            row["total_ms"]
        )

    print(f"trace_files={len(trace_paths)}")
    print(f"comm_kernel_rows={len(rows)}")
    print(f"nccl_kernel_total_ms={totals.get('nccl', 0.0):.3f}")
    print(f"deepep_kernel_total_ms={totals.get('deepep', 0.0):.3f}")
    print(f"all_to_all_kernel_total_ms={totals.get('all_to_all', 0.0):.3f}")
    print(
        f"custom_allreduce_kernel_total_ms={totals.get('custom_allreduce', 0.0):.3f}"
    )
    print(f"dispatch_combine_kernel_total_ms={totals.get('dispatch_combine', 0.0):.3f}")
    print(f"other_comm_kernel_total_ms={totals.get('other_comm', 0.0):.3f}")
    print(
        f"comm_kernel_total_ms={sum(totals.values()):.3f}"
    )
    for row in rows[: args.top]:
        print(
            "comm_kernel="
            f"{row['category']}\t{row['total_ms']:.3f} ms\t{row['calls']} calls\t"
            f"{row['kernel'][:180]}"
        )


if __name__ == "__main__":
    main()
