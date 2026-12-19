#!/usr/bin/env python3
"""Figure (JA and EN): startup time of the eight cache cells, split by log records.

Reads results/factorial_summary.json and writes figures/factorial_ja.png and figures/factorial_en.png.
"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
S = json.loads((HERE / "results" / "factorial_summary.json").read_text())
plt.rcParams["font.family"] = ["Hiragino Sans", "Helvetica Neue", "Arial"]
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
INK, MUTED, GRID = "#1f2933", "#52606d", "#d9dee4"
KEYS = [("backbone_first_torch_compile_s_median", "#8a63a8"), ("helper_functions_first_pass_sum_s_median", "#d98c2b"),
        ("backbone_second_compile_s_median", "#3b6ea5"), ("other_s_median", "#b8c0c8")]
T = {
    "ja": {"title": "追加の計測：3 つのキャッシュの有無と起動時間 (各 3 回の中央値)",
           "sub": "TPU v6e-1、Qwen3-8B、vllm-torchtpu 0.33.0、2026-12-18。モデルのキャッシュはあり。各回の前に 4 か所を削除し、「あり」の分だけ基準の状態を戻した",
           "x": "起動時間 (秒)。serve.sh の開始から GET /health が 200 を返すまで",
           "leg": ["モデルの本体の 1 回目の torch.compile (ログの値)", "補助関数の 6 つのコンパイルの合計 (ログの値の和)",
                   "モデルの本体の 2 回目のコンパイル (ログの値)", "残り (起動時間から上の 3 つを引いた値)"],
           "on": "あり", "off": "空", "hdr": "vLLM / Tier-3 / Tier-2", "unit": "秒"},
    "en": {"title": "Additional measurement: startup time by the presence of three caches (median of 3 each)",
           "sub": "TPU v6e-1, Qwen3-8B, vllm-torchtpu 0.33.0, 2026-12-18. Model cache present. Before each start the four locations were removed and the 'present' parts restored from a saved state",
           "x": "Startup time (s). From launching serve.sh until GET /health returns 200",
           "leg": ["First torch.compile of the backbone (log value)", "Six helper-function compilations (sum of log values)",
                   "Second compilation of the backbone (log value)", "Remainder (startup time minus the three above)"],
           "on": "present", "off": "empty", "hdr": "vLLM / Tier-3 / Tier-2", "unit": "s"},
}
for lang, t in T.items():
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=150)
    cells = S["cells"]
    ys = list(range(len(cells)))[::-1]
    for y, c in zip(ys, cells):
        left = 0.0
        for k, col in KEYS:
            ax.barh(y, c[k], left=left, color=col, height=0.62, edgecolor="white", linewidth=0.8)
            if c[k] >= 14:
                ax.text(left + c[k] / 2, y, f"{c[k]:.0f}", ha="center", va="center", fontsize=9, color="white" if col != "#b8c0c8" else INK)
            left += c[k]
        ax.text(c["median_s"] + 4, y, f"{c['median_s']:.2f} {t['unit']}", va="center", fontsize=10.5, color=INK, fontweight="bold")
    f = lambda v: t["on"] if v else t["off"]
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{f(c['vllm'])} / {f(c['tier3'])} / {f(c['tier2'])}" for c in cells], fontsize=10.5, color=INK)
    ax.text(-0.01, 1.01, t["hdr"], transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color=MUTED)
    ax.set_xlim(0, 380)
    ax.set_xlabel(t["x"], fontsize=10, color=MUTED)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, col in KEYS]
    ax.legend(handles, t["leg"], loc="lower right", fontsize=9, frameon=False)
    fig.suptitle(t["title"], x=0.02, y=0.985, ha="left", fontsize=13.5, color=INK, fontweight="bold")
    fig.text(0.02, 0.915, t["sub"], fontsize=8.6, color=MUTED)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.12)
    out = OUT / f"factorial_{lang}.png"
    fig.savefig(out, facecolor="white"); plt.close(fig); print(out.name, lang)
