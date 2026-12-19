#!/usr/bin/env python3
"""Summarize the cache factorial (measured 2026-12-18 on TPU v6e-1).

Reads results/results.jsonl (one record per start, written by
factorial_startup.py) and prints results/factorial_summary.json. Nothing is
measured here.

Three fields come from the server logs and not from results.jsonl: the weight
download time, the torch_compile_cache hash, and the count of "Directly load
the compiled graph" lines. The server logs are not published. If
results/sanitized_logs.tgz exists (your own run; see the README), the fields
are read from the logs with the regular expressions below. Otherwise they are
read from results/log_derived.json, which holds the values those same
expressions gave on the logs of the published run.

Usage: uv run python summarize.py > results/factorial_summary.json
"""

import json
import pathlib
import re
import statistics
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
LOG_TGZ = RESULTS / "sanitized_logs.tgz"
MB = 1_000_000
LOCATIONS = ("tier3", "vllm", "xla", "shm")
PHASE_KEYS = (
    "backbone_first_torch_compile_s",
    "helper_functions_first_pass_sum_s",
    "backbone_second_compile_s",
    "init_engine_s",
)
SOURCE = (
    "results/ (measured 2026-12-18 UTC, TPU v6e-1, europe-west4-a, "
    "on-demand, vllm-torchtpu 0.33.0)"
)
DEFINITION = (
    "startup_seconds: from launching serve.sh until GET /health first "
    "returns 200, polled every 2 s. Before every factorial start the server "
    "is stopped, the four locations (tier3, vllm, xla, "
    "/dev/shm/torch_tpu_cache) are removed and the 'gold' parts of the cell "
    "are restored with cp -a."
)
NOTE = (
    "other_s_median is a remainder (median startup minus the three medians "
    "above it), not a measured phase. A2 and A3 removed the model directory, "
    "but their logs have no weight download record, so they are not treated "
    "as starts with a download."
)


def load_logs() -> dict[str, str] | None:
    """Reads the server logs if the archive exists.

    Returns:
        Log text by file name, or None if results/sanitized_logs.tgz is
        absent.
    """
    if not LOG_TGZ.exists():
        return None
    logs = {}
    with tarfile.open(LOG_TGZ) as tf:
        for m in tf.getmembers():
            if m.isfile():
                text = tf.extractfile(m).read().decode(errors="replace")
                logs[pathlib.Path(m.name).name] = text
    return logs


def from_log(
    r: dict, logs: dict[str, str] | None, derived: dict | None
) -> dict:
    """Returns the three log-derived fields of one start.

    Args:
        r: One record of results.jsonl.
        logs: Log text by file name, or None to use `derived`.
        derived: Contents of results/log_derived.json; used when `logs` is
            None.

    Returns:
        The weight download seconds (None if the log has no such record), the
        torch_compile_cache hashes in the log, and the number of "Directly
        load the compiled graph" lines.
    """
    if logs is None:
        return derived[r["trial_id"]]
    log = logs[r["log"]]
    dl = re.search(
        r"Time spent downloading weights for \S+ ([\d.]+) seconds", log
    )
    hashes = re.findall(r"torch_compile_cache/([0-9a-f]{10})/", log)
    return {
        "weights_download_s": float(dl.group(1)) if dl else None,
        "torch_compile_cache_hash": sorted(set(hashes)),
        "directly_load_lines": len(
            re.findall(r"Directly load the compiled graph", log)
        ),
    }


def phases(r: dict, logs: dict[str, str] | None, derived: dict | None) -> dict:
    """Collects the times and counts of one start.

    Args:
        r: One record of results.jsonl.
        logs: Log text by file name, or None to use `derived`.
        derived: Contents of results/log_derived.json.

    Returns:
        Times printed in the log and the log-derived fields. The helper sum
        is the sum of the compilation passes before the first "model
        backbone" pass.
    """
    m = r["milestones"]
    p = m["precompile_passes"]
    first_backbone = next(
        i for i, x in enumerate(p) if x[0] == "model backbone"
    )
    d = from_log(r, logs, derived)
    return {
        "backbone_first_torch_compile_s": m["torch_compile_total_s"][0],
        "helper_functions_first_pass_sum_s": round(
            sum(x[1] for x in p[:first_backbone]), 2
        ),
        "backbone_second_compile_s": p[first_backbone][1],
        "init_engine_s": m["init_engine_s"],
        "init_engine_compilation_s": m["init_engine_compilation_s"],
        "weights_load_s": m["weights_load_s"][0],
        "weights_download_s": d["weights_download_s"],
        "torch_compile_cache_hash": d["torch_compile_cache_hash"],
        "saved_compiled_artifact_lines": m["saved_artifact_lines"],
        "directly_load_lines": d["directly_load_lines"],
        "compile_range_s": [x[1] for x in m["compile_range_s"]],
    }


def state(s: dict) -> dict:
    """Converts a cache snapshot to file counts and megabytes.

    Args:
        s: A "cache_before" or "cache_after" value of a record.

    Returns:
        For each of the four locations, the file count and the size in MB
        (10^6 bytes), rounded to one decimal.
    """
    return {
        k: {"files": s[k]["files"], "mb": round(s[k]["bytes"] / MB, 1)}
        for k in LOCATIONS
    }


def rec(r: dict, logs: dict[str, str] | None, derived: dict | None) -> dict:
    """Builds the summary entry of one start.

    Args:
        r: One record of results.jsonl.
        logs: Log text by file name, or None to use `derived`.
        derived: Contents of results/log_derived.json.

    Returns:
        The identifying fields, the startup time, the cache state before and
        after, and the values from `phases`.
    """
    out = {
        "trial_id": r["trial_id"],
        "label": r["label"],
        "started_utc": r["started_utc"],
        "startup_seconds": r["startup_seconds"],
        "before": state(r["cache_before"]),
        "after": state(r["cache_after"]),
    }
    out.update(phases(r, logs, derived))
    if "cell" in r:
        out.update({"order_index": r["order_index"], "rep": r["rep"]})
    return out


def med(xs: list[float]) -> float:
    """Returns the median rounded to two decimals."""
    return round(statistics.median(xs), 2)


def cell_summary(
    records: list[dict],
    v: int,
    t3: int,
    t2: int,
    logs: dict[str, str] | None,
    derived: dict | None,
) -> dict:
    """Summarizes the starts of one combination of the three factors.

    Args:
        records: All records of results.jsonl.
        v: 1 if the vllm location was restored, else 0.
        t3: 1 if the tier3 location was restored, else 0.
        t2: 1 if the Tier-2 location was restored, else 0.
        logs: Log text by file name, or None to use `derived`.
        derived: Contents of results/log_derived.json.

    Returns:
        The startup times in repetition order, their median, the medians of
        the logged times, and the remainder (median startup minus three of
        those medians).
    """
    cell = {"V": v, "T3": t3, "T2": t2}
    rs = sorted(
        (r for r in records if r.get("cell") == cell),
        key=lambda r: r["rep"],
    )
    ph = [phases(r, logs, derived) for r in rs]
    s = [r["startup_seconds"] for r in rs]
    c = {
        "vllm": v,
        "tier3": t3,
        "tier2": t2,
        "startup_seconds": s,
        "median_s": med(s),
        "order_index": [r["order_index"] for r in rs],
    }
    for k in PHASE_KEYS:
        c[k + "_median"] = med([p[k] for p in ph])
    c["other_s_median"] = round(
        c["median_s"]
        - c["backbone_first_torch_compile_s_median"]
        - c["helper_functions_first_pass_sum_s_median"]
        - c["backbone_second_compile_s_median"],
        2,
    )
    c["torch_compile_cache_hash"] = sorted(
        {h for p in ph for h in p["torch_compile_cache_hash"]}
    )
    c["after_files"] = [
        {k: r["cache_after"][k]["files"] for k in ("tier3", "vllm", "shm")}
        for r in rs
    ]
    return c


def main() -> None:
    """Prints the summary JSON to standard output."""
    lines = (RESULTS / "results.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    logs = load_logs()
    derived = None
    if logs is None:
        derived = json.loads((RESULTS / "log_derived.json").read_text())
    cells = [
        cell_summary(records, v, t3, t2, logs, derived)
        for v in (0, 1)
        for t3 in (0, 1)
        for t2 in (0, 1)
    ]
    gold = json.loads((RESULTS / "gold_summary.json").read_text())
    run_order = json.loads((RESULTS / "run_order.json").read_text())
    summary = {
        "source": SOURCE,
        "definition": DEFINITION,
        "note": NOTE,
        "gold": {
            k: {"files": v["files"], "mb": round(v["bytes"] / MB, 1)}
            for k, v in gold.items()
        },
        "seed_and_order": run_order["seed"],
        "prep_and_extra": [
            rec(r, logs, derived) for r in records if "cell" not in r
        ],
        "cells": cells,
        "trials": [rec(r, logs, derived) for r in records if "cell" in r],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
