#!/usr/bin/env python3
"""Figure (JA and EN): startup time of the eight cache cells.

Each bar is the median startup time of one combination, split by times
printed in the server log.

Reads results/factorial_summary.json and writes figures/factorial_ja.png and
figures/factorial_en.png.

Usage: uv run python make_figure.py
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "figures"
INK = "#1f2933"
MUTED = "#52606d"
GRID = "#d9dee4"
REMAINDER_COLOR = "#b8c0c8"
KEYS = [
    ("backbone_first_torch_compile_s_median", "#8a63a8"),
    ("helper_functions_first_pass_sum_s_median", "#d98c2b"),
    ("backbone_second_compile_s_median", "#3b6ea5"),
    ("other_s_median", REMAINDER_COLOR),
]
TEXT = {
    "ja": {
        "title": (
            "追加の計測：3 つのキャッシュの有無と起動時間 (各 3 回の中央値)"
        ),
        "sub": (
            "TPU v6e-1、Qwen3-8B、vllm-torchtpu 0.33.0、2026-12-18。"
            "モデルのキャッシュはあり。各回の前に 4 か所を削除し、"
            "「あり」の分だけ基準の状態を戻した"
        ),
        "x": (
            "起動時間 (秒)。serve.sh の開始から GET /health が 200 を返すまで"
        ),
        "leg": [
            "モデルの本体の 1 回目の torch.compile (ログの値)",
            "補助関数の 6 つのコンパイルの合計 (ログの値の和)",
            "モデルの本体の 2 回目のコンパイル (ログの値)",
            "残り (起動時間から上の 3 つを引いた値)",
        ],
        "on": "あり",
        "off": "空",
        "hdr": "vLLM / Tier-3 / Tier-2",
        "unit": "秒",
    },
    "en": {
        "title": (
            "Additional measurement: startup time by the presence of three "
            "caches (median of 3 each)"
        ),
        "sub": (
            "TPU v6e-1, Qwen3-8B, vllm-torchtpu 0.33.0, 2026-12-18. Model "
            "cache present. Before each start the four locations were "
            "removed and the 'present' parts restored from a saved state"
        ),
        "x": (
            "Startup time (s). From launching serve.sh until GET /health "
            "returns 200"
        ),
        "leg": [
            "First torch.compile of the backbone (log value)",
            "Six helper-function compilations (sum of log values)",
            "Second compilation of the backbone (log value)",
            "Remainder (startup time minus the three above)",
        ],
        "on": "present",
        "off": "empty",
        "hdr": "vLLM / Tier-3 / Tier-2",
        "unit": "s",
    },
}


def draw(cells: list[dict], lang: str, t: dict) -> pathlib.Path:
    """Draws the stacked horizontal bars for one language.

    Args:
        cells: The "cells" list of factorial_summary.json.
        lang: Language code used in the file name: "ja" or "en".
        t: Labels for that language (an entry of TEXT).

    Returns:
        Path of the PNG that was written.
    """
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=150)
    ys = list(range(len(cells)))[::-1]
    for y, c in zip(ys, cells, strict=True):
        left = 0.0
        for k, col in KEYS:
            ax.barh(
                y,
                c[k],
                left=left,
                color=col,
                height=0.62,
                edgecolor="white",
                linewidth=0.8,
            )
            if c[k] >= 14:
                ax.text(
                    left + c[k] / 2,
                    y,
                    f"{c[k]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if col != REMAINDER_COLOR else INK,
                )
            left += c[k]
        ax.text(
            c["median_s"] + 4,
            y,
            f"{c['median_s']:.2f} {t['unit']}",
            va="center",
            fontsize=10.5,
            color=INK,
            fontweight="bold",
        )

    def state(v: int) -> str:
        return t["on"] if v else t["off"]

    ax.set_yticks(ys)
    ax.set_yticklabels(
        [
            f"{state(c['vllm'])} / {state(c['tier3'])} / {state(c['tier2'])}"
            for c in cells
        ],
        fontsize=10.5,
        color=INK,
    )
    ax.text(
        -0.01,
        1.01,
        t["hdr"],
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color=MUTED,
    )
    ax.set_xlim(0, 380)
    ax.set_xlabel(t["x"], fontsize=10, color=MUTED)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, col in KEYS]
    ax.legend(handles, t["leg"], loc="lower right", fontsize=9, frameon=False)
    fig.suptitle(
        t["title"],
        x=0.02,
        y=0.985,
        ha="left",
        fontsize=13.5,
        color=INK,
        fontweight="bold",
    )
    fig.text(0.02, 0.915, t["sub"], fontsize=8.6, color=MUTED)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.12)
    out = OUT / f"factorial_{lang}.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    """Writes the JA and EN figures."""
    OUT.mkdir(exist_ok=True)
    summary = json.loads(
        (HERE / "results" / "factorial_summary.json").read_text()
    )
    plt.rcParams["font.family"] = ["Hiragino Sans", "Helvetica Neue", "Arial"]
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    for lang, t in TEXT.items():
        out = draw(summary["cells"], lang, t)
        print(out.name, lang)


if __name__ == "__main__":
    main()
