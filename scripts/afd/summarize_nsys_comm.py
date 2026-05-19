#!/usr/bin/env python3
"""Summarize NCCL/DeepEP communication kernels from an Nsight Systems export."""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
from pathlib import Path


COMM_RE = re.compile(
    r"(nccl|deep[_-]?ep|deepep|all[_-]?to[_-]?all|all[_-]?reduce|dispatch|combine)",
    re.IGNORECASE,
)


def _existing_table(conn: sqlite3.Connection, candidates: list[str]) -> str | None:
    names = {
        row[0]
        for row in conn.execute(
            "select name from sqlite_master where type='table'"
        ).fetchall()
    }
    for candidate in candidates:
        if candidate in names:
            return candidate
    return None


def _string_expr(conn: sqlite3.Connection, kernel_table: str) -> str:
    columns = {
        row[1]
        for row in conn.execute(f"pragma table_info({kernel_table})").fetchall()
    }
    if "demangledName" in columns:
        return "coalesce(k.demangledName, k.shortName, k.name)"
    if "shortName" in columns:
        return "coalesce(k.shortName, k.name)"
    if "name" in columns:
        strings = _existing_table(conn, ["StringIds", "StringIdsTable"])
        if strings is not None:
            string_cols = {
                row[1] for row in conn.execute(f"pragma table_info({strings})").fetchall()
            }
            value_col = "value" if "value" in string_cols else "str"
            return f"(select s.{value_col} from {strings} s where s.id = k.name)"
        return "k.name"
    raise RuntimeError(f"Cannot find a kernel name column in {kernel_table}")


def summarize(sqlite_path: Path) -> list[dict[str, object]]:
    conn = sqlite3.connect(str(sqlite_path))
    try:
        kernel_table = _existing_table(conn, ["CUPTI_ACTIVITY_KIND_KERNEL"])
        if kernel_table is None:
            return []
        name_expr = _string_expr(conn, kernel_table)
        rows = conn.execute(
            f"""
            select {name_expr} as kernel_name,
                   count(*) as calls,
                   sum(k.end - k.start) / 1000000.0 as total_ms,
                   avg(k.end - k.start) / 1000.0 as avg_us,
                   max(k.end - k.start) / 1000.0 as max_us
            from {kernel_table} k
            group by kernel_name
            order by total_ms desc
            """
        ).fetchall()
    finally:
        conn.close()

    out = []
    for name, calls, total_ms, avg_us, max_us in rows:
        name = str(name)
        if not COMM_RE.search(name):
            continue
        lname = name.lower()
        category = "nccl" if "nccl" in lname else "deepep"
        out.append(
            {
                "category": category,
                "kernel": name,
                "calls": int(calls),
                "total_ms": float(total_ms or 0.0),
                "avg_us": float(avg_us or 0.0),
                "max_us": float(max_us or 0.0),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()

    rows = summarize(args.sqlite)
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

    print(f"comm_kernel_rows={len(rows)}")
    print(f"nccl_kernel_total_ms={totals.get('nccl', 0.0):.3f}")
    print(f"deepep_kernel_total_ms={totals.get('deepep', 0.0):.3f}")
    print(
        f"comm_kernel_total_ms={totals.get('nccl', 0.0) + totals.get('deepep', 0.0):.3f}"
    )
    for row in rows[: args.top]:
        print(
            "comm_kernel="
            f"{row['category']}\t{row['total_ms']:.3f} ms\t{row['calls']} calls\t"
            f"{row['kernel'][:180]}"
        )


if __name__ == "__main__":
    main()
