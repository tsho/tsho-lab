"""Turn results/*.jsonl into the table and figure the blog post needs.

    python3 summarize.py                    # all results
    python3 summarize.py --markdown         # markdown table for the post
    python3 summarize.py --plot             # figure comparing hardware

Repeated runs of the same config (gke/submit-jobs.sh REPEATS=N, recorded as
`trial`) are grouped per hardware + config. With more than one trial the table
reports the median of the per-trial medians, the min-max range of tok/s, and the
number of trials. A single run per config prints the original one-row layout.

The figure is the point of the whole exercise: the same ZeRO stages on NVLink
hardware and on PCIe-only hardware, so the communication cost is visible rather
than asserted.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

# dataviz: categorical slots in fixed order, never cycled.
SERIES = ["#2a78d6", "#008300", "#e87ba4", "#eda100"]
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8880"
SURFACE = "#fcfcfb"
GRID = "#e6e5e0"


def load() -> list[dict]:
    if not RESULTS_DIR.exists():
        raise SystemExit(f"no results yet: {RESULTS_DIR}")
    rows = []
    for f in sorted(RESULTS_DIR.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit("results files are empty")
    return rows


def label(r: dict) -> str:
    # FSDP records carry `strategy`; ZeRO records carry `zero_stage`.
    if r.get("strategy"):
        return r["strategy"]
    s = f"ZeRO-{r['zero_stage']}" if r.get("zero_stage") else "DDP (stage 0)"
    return s + (" +offload" if r.get("offload") else "")


def _sort_key(r: dict) -> tuple:
    # DeepSpeed rows first (by stage, then variant), then FSDP rows (by strategy
    # name), so the comparison reads engine-by-engine.
    if r.get("zero_stage") is not None:
        return (0, r.get("zero_stage") or 0, r.get("strategy") or "")
    if r.get("strategy"):
        return (1, 99, r["strategy"])
    return (0, 0, "")


def hw(r: dict) -> str:
    e = r["env"]
    nv = e.get("nvlink_active_links")
    link = "NVLink" if nv else "PCIe"
    return f"{e['gpu_name']} x{e['gpu_count']} ({link})"


def _median(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def aggregate(rs: list[dict]) -> dict:
    """Collapse the trials of one config into one row.

    tok/s and step ms: median of the per-trial medians (each trial already
    reports the median over its measured steps), plus the min-max of tok/s.
    Peak memory: the max over completed trials, since the worst trial decides
    whether the config fits. NCCL share: median over trials that ran the
    profiler. OOM trials count towards `trials` and the status column but not
    towards the statistics (unless every trial OOMed)."""
    ok = [r for r in rs if not r.get("oom") and r.get("tokens_per_sec_global")]
    tps = [r["tokens_per_sec_global"] for r in ok]
    fracs = [(r.get("profile") or {}).get("comm_fraction") for r in ok]
    leafs = sorted({r["leaf_modules"] for r in rs if r.get("leaf_modules") is not None})
    # Peak memory from completed trials; an OOM trial's peak is wherever it died.
    allocs = [r["peak_alloc_gb"] for r in (ok or rs) if r.get("peak_alloc_gb") is not None]
    return {
        "label": label(rs[0]),
        "sort": _sort_key(rs[0]),
        "trials": len(rs),
        "ok": len(ok),
        "oom": sum(1 for r in rs if r.get("oom")),
        "tps": _median(tps),
        "tps_min": min(tps) if tps else None,
        "tps_max": max(tps) if tps else None,
        "step_ms": _median([r.get("step_ms_median") for r in ok]),
        "peak_alloc_gb": max(allocs) if allocs else None,
        "comm_fraction": _median(fracs),
        "leaf_modules": "/".join(str(x) for x in leafs) if leafs else None,
    }


def group(rows: list[dict]) -> dict[str, list[dict]]:
    """{hardware: [aggregated row per config]}, configs in engine order."""
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (hw(r), label(r), r.get("model"), r.get("seq_len"), r.get("micro_batch"))
        buckets[key].append(r)
    by_hw: dict[str, list[dict]] = defaultdict(list)
    for key, rs in buckets.items():
        row = aggregate(rs)
        row["model"], row["seq_len"], row["micro_batch"] = key[2], key[3], key[4]
        by_hw[key[0]].append(row)
    for rs in by_hw.values():
        rs.sort(key=lambda a: a["sort"])
    return by_hw


def _status(a: dict) -> str:
    if a["oom"] == 0:
        return "ok"
    if a["trials"] == 1:
        return "**OOM**"
    return f"**OOM** {a['oom']}/{a['trials']}"


def _fmt_int(x) -> str:
    return f"{round(x):,}" if x else "—"


def table(rows: list[dict], markdown: bool) -> None:
    for hardware, rs in group(rows).items():
        print()
        print(f"### {hardware}")
        print(f"model {rs[0]['model']} · seq {rs[0]['seq_len']} · micro-batch {rs[0]['micro_batch']}")
        print()
        multi = any(a["trials"] > 1 for a in rs)
        show_leaf = any(a["leaf_modules"] is not None for a in rs)
        if multi:
            hdr = ["config", "trials", "tok/s (median)", "tok/s min-max", "step ms",
                   "peak alloc GB (max)", "NCCL share"]
            widths = [22, 7, 15, 18, 10, 20, 12]
        else:
            hdr = ["config", "tok/s", "step ms", "peak alloc GB", "NCCL share"]
            widths = [20, 10, 10, 16, 12]
        if show_leaf:
            hdr.append("leaf modules")
            widths.append(14)
        hdr.append("status")

        def emit(cells: list[str]) -> None:
            if markdown:
                print("| " + " | ".join(cells) + " |")
            else:
                head = f"{cells[0]:<{widths[0]}}"
                head += "".join(f"{c:>{w}}" for c, w in zip(cells[1:-1], widths[1:]))
                print(f"{head}  {cells[-1]}")

        emit(hdr)
        if markdown:
            print("|" + "|".join(["---"] * len(hdr)) + "|")
        for a in rs:
            frac = a["comm_fraction"]
            if multi:
                rng = (f"{_fmt_int(a['tps_min'])}-{_fmt_int(a['tps_max'])}"
                       if a["tps_min"] is not None else "—")
                cells = [
                    a["label"],
                    str(a["trials"]),
                    _fmt_int(a["tps"]),
                    rng,
                    f"{a['step_ms']:.1f}" if a["step_ms"] else "—",
                    f"{a['peak_alloc_gb']}" if a["peak_alloc_gb"] is not None else "—",
                    f"{frac:.1%}" if frac is not None else "—",
                ]
            else:
                cells = [
                    a["label"],
                    _fmt_int(a["tps"]),
                    f"{a['step_ms']}" if a["step_ms"] else "—",
                    f"{a['peak_alloc_gb']}",
                    f"{frac:.1%}" if frac is not None else "—",
                ]
            if show_leaf:
                cells.append(a["leaf_modules"] if a["leaf_modules"] is not None else "—")
            cells.append(_status(a))
            emit(cells)


def plot(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # One bar per hardware + config: the median over trials (see aggregate()).
    by_hw = {h: [a for a in rs if a["tps"]] for h, rs in group(rows).items()}
    by_hw = {h: rs for h, rs in by_hw.items() if rs}
    if not by_hw:
        raise SystemExit("nothing to plot (all runs OOMed?)")

    stages = sorted({a["label"] for rs in by_hw.values() for a in rs},
                    key=lambda s: (("offload" in s), s))

    fig, (ax_t, ax_c) = plt.subplots(
        2, 1, figsize=(8.0, 6.6), sharex=True, gridspec_kw={"hspace": 0.16}
    )
    fig.patch.set_facecolor(SURFACE)

    width = 0.8 / max(len(by_hw), 1)
    for i, (hardware, rs) in enumerate(sorted(by_hw.items())):
        color = SERIES[i % len(SERIES)]
        lookup = {a["label"]: a for a in rs}
        xs = [j + i * width - 0.4 + width / 2 for j in range(len(stages))]
        tput = [lookup[s]["tps"] if s in lookup else 0 for s in stages]
        share = [
            (lookup[s]["comm_fraction"] or 0) * 100 if s in lookup else 0
            for s in stages
        ]
        # 4px-equivalent rounded ends are an HTML affordance; in matplotlib we
        # keep bars thin and separated by a surface-coloured gap instead.
        ax_t.bar(xs, tput, width=width * 0.88, color=color, label=hardware, zorder=3)
        ax_c.bar(xs, share, width=width * 0.88, color=color, label=hardware, zorder=3)

    for ax, ylabel in ((ax_t, "throughput (tokens/sec)"), (ax_c, "NCCL share of CUDA time (%)")):
        ax.set_facecolor(SURFACE)
        ax.set_ylabel(ylabel, color=INK2, fontsize=11)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#d5d4cd")
        ax.tick_params(colors=MUTED, labelsize=10)

    ax_c.set_xticks(range(len(stages)))
    ax_c.set_xticklabels(stages, fontsize=10, color=INK2)
    ax_t.set_title(
        "Sharding buys memory. The interconnect decides what it costs.",
        color=INK, fontsize=13, fontweight="bold", loc="left", pad=12,
    )
    leg = ax_t.legend(frameon=False, fontsize=10, loc="upper right")
    for t in leg.get_texts():
        t.set_color(INK2)

    fig.tight_layout()
    out = RESULTS_DIR / "zero_stages_comparison.png"
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    rows = load()
    table(rows, args.markdown)
    if args.plot:
        plot(rows)


if __name__ == "__main__":
    main()
