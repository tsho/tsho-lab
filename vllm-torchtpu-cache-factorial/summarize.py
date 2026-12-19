#!/usr/bin/env python3
"""Summarize the cache factorial (measured 2026-12-18 on TPU v6e-1).

Reads results/results.jsonl (one record per start, written by factorial_startup.py)
and prints results/factorial_summary.json. Nothing is measured here.

Three fields come from the server logs and not from results.jsonl: the weight
download time, the torch_compile_cache hash, and the count of "Directly load the
compiled graph" lines. The server logs are not published. If
results/sanitized_logs.tgz exists (your own run; see the README), the fields
are read from the logs with the regular expressions below. Otherwise they are
read from results/log_derived.json, which holds the values those same
expressions gave on the logs of the published run.

Usage: python summarize.py > results/factorial_summary.json
"""
import json, pathlib, re, statistics, tarfile

HERE = pathlib.Path(__file__).resolve().parent
R = [json.loads(l) for l in (HERE / "results" / "results.jsonl").read_text().splitlines()]
LOGS = {}
LOG_TGZ = HERE / "results" / "sanitized_logs.tgz"
if LOG_TGZ.exists():
    with tarfile.open(LOG_TGZ) as tf:
        for m in tf.getmembers():
            if m.isfile():
                LOGS[pathlib.Path(m.name).name] = tf.extractfile(m).read().decode(errors="replace")
    DERIVED = None
else:
    DERIVED = json.loads((HERE / "results" / "log_derived.json").read_text())
MB = 1_000_000


def from_log(r):
    if DERIVED is not None:
        return DERIVED[r["trial_id"]]
    log = LOGS[r["log"]]
    dl = re.search(r"Time spent downloading weights for \S+ ([\d.]+) seconds", log)
    return {
        "weights_download_s": float(dl.group(1)) if dl else None,
        "torch_compile_cache_hash": sorted(set(re.findall(r"torch_compile_cache/([0-9a-f]{10})/", log))),
        "directly_load_lines": len(re.findall(r"Directly load the compiled graph", log)),
    }


def phases(r):
    m = r["milestones"]
    p = m["precompile_passes"]
    first_backbone = next(i for i, x in enumerate(p) if x[0] == "model backbone")
    d = from_log(r)
    return {
        "backbone_first_torch_compile_s": m["torch_compile_total_s"][0],
        "helper_functions_first_pass_sum_s": round(sum(x[1] for x in p[:first_backbone]), 2),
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


def state(s):
    return {k: {"files": s[k]["files"], "mb": round(s[k]["bytes"] / MB, 1)} for k in ("tier3", "vllm", "xla", "shm")}


def rec(r):
    out = {"trial_id": r["trial_id"], "label": r["label"], "started_utc": r["started_utc"],
           "startup_seconds": r["startup_seconds"], "before": state(r["cache_before"]),
           "after": state(r["cache_after"])}
    out.update(phases(r))
    if "cell" in r:
        out.update({"order_index": r["order_index"], "rep": r["rep"]})
    return out


med = lambda xs: round(statistics.median(xs), 2)
cells = []
for v in (0, 1):
    for t3 in (0, 1):
        for t2 in (0, 1):
            rs = sorted((r for r in R if r.get("cell") == {"V": v, "T3": t3, "T2": t2}), key=lambda r: r["rep"])
            ph = [phases(r) for r in rs]
            s = [r["startup_seconds"] for r in rs]
            c = {"vllm": v, "tier3": t3, "tier2": t2, "startup_seconds": s, "median_s": med(s),
                 "order_index": [r["order_index"] for r in rs]}
            for k in ("backbone_first_torch_compile_s", "helper_functions_first_pass_sum_s",
                      "backbone_second_compile_s", "init_engine_s"):
                c[k + "_median"] = med([p[k] for p in ph])
            c["other_s_median"] = round(c["median_s"] - c["backbone_first_torch_compile_s_median"]
                                        - c["helper_functions_first_pass_sum_s_median"]
                                        - c["backbone_second_compile_s_median"], 2)
            c["torch_compile_cache_hash"] = sorted({h for p in ph for h in p["torch_compile_cache_hash"]})
            c["after_files"] = [{k: r["cache_after"][k]["files"] for k in ("tier3", "vllm", "shm")} for r in rs]
            cells.append(c)
gold = json.loads((HERE / "results" / "gold_summary.json").read_text())
print(json.dumps({
    "source": "results/ (measured 2026-12-18 UTC, TPU v6e-1, europe-west4-a, on-demand, vllm-torchtpu 0.33.0)",
    "definition": "startup_seconds: from launching serve.sh until GET /health first returns 200, polled every 2 s. Before every factorial start the server is stopped, the four locations (tier3, vllm, xla, /dev/shm/torch_tpu_cache) are removed and the 'gold' parts of the cell are restored with cp -a.",
    "note": "other_s_median is a remainder (median startup minus the three medians above it), not a measured phase. A2 and A3 removed the model directory, but their logs have no weight download record, so they are not treated as starts with a download.",
    "gold": {k: {"files": v["files"], "mb": round(v["bytes"] / MB, 1)} for k, v in gold.items()},
    "seed_and_order": json.loads((HERE / "results" / "run_order.json").read_text())["seed"],
    "prep_and_extra": [rec(r) for r in R if "cell" not in r],
    "cells": cells,
    "trials": [rec(r) for r in R if "cell" in r],
}, indent=2, ensure_ascii=False))
