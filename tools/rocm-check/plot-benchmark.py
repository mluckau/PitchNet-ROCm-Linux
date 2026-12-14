#!/usr/bin/env python3
"""Renders docs/rocm-performance.png from the vocoder measurements in
docs/rocm-linux.md.

Run with any python3 that has matplotlib:  python3 tools/rocm-check/plot-benchmark.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Vocoder render times in ms, best of several runs after warm-up.
# RX 9070 XT (gfx1201), ROCm 7.2.4, Ryzen 9 5900X CPU, RelWithDebInfo build.
FRAMES = [512, 1024, 2048, 4096]
CPU_MS = [637, 1348, 2815, 5778]
GPU_MS = [155, 288, 412, 742]
# 512 output samples per mel frame at 44.1 kHz (PC-NSF-HiFiGAN hop size).
AUDIO_SECONDS = [f * 512 / 44100 for f in FRAMES]

CPU_COLOR = "#64748b"
GPU_COLOR = "#e8452c"
INK = "#1e293b"
MUTED = "#64748b"


def main() -> int:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
        }
    )

    fig, (ax, ax_speed) = plt.subplots(
        1, 2, figsize=(13.5, 6.4), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    fig.patch.set_facecolor("white")

    labels = [
        f"{f} Frames\n(~{s:.0f} s Audio)" for f, s in zip(FRAMES, AUDIO_SECONDS)
    ]
    x = range(len(FRAMES))
    width = 0.38

    bars_cpu = ax.bar(
        [i - width / 2 for i in x],
        CPU_MS,
        width,
        color=CPU_COLOR,
        label="CPU (Ryzen 9 5900X)",
        zorder=3,
    )
    bars_gpu = ax.bar(
        [i + width / 2 for i in x],
        GPU_MS,
        width,
        color=GPU_COLOR,
        label="GPU (ROCm / RX 9070 XT)",
        zorder=3,
    )

    for bar, value in zip(bars_cpu, CPU_MS):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 90,
            f"{value} ms",
            ha="center",
            va="bottom",
            color=CPU_COLOR,
            fontsize=10,
        )
    for bar, value, cpu, gpu in zip(bars_gpu, GPU_MS, CPU_MS, GPU_MS):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 90,
            f"{value} ms",
            ha="center",
            va="bottom",
            color=GPU_COLOR,
            fontweight="bold",
            fontsize=10,
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rechenzeit für den Vocoder (ms)")
    ax.set_title("PitchNet Vocoder: CPU vs. ROCm-GPU", loc="left", pad=26)
    ax.set_ylim(0, max(CPU_MS) * 1.16)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    # --- Speedup panel -----------------------------------------------------
    speedups = [cpu / gpu for cpu, gpu in zip(CPU_MS, GPU_MS)]
    y = list(range(len(FRAMES)))[::-1]
    ax_speed.barh(y, speedups, color=GPU_COLOR, height=0.55, zorder=3)
    for yi, s in zip(y, speedups):
        ax_speed.text(
            s + 0.12,
            yi,
            f"{s:.1f}×",
            va="center",
            fontweight="bold",
            color=INK,
        )
    ax_speed.axvline(1.0, color=CPU_COLOR, linestyle="--", linewidth=1.2)
    ax_speed.text(
        1.12, len(FRAMES) - 1 + 0.42, "CPU = 1×", color=CPU_COLOR, fontsize=9, ha="left"
    )
    ax_speed.set_yticks(y)
    ax_speed.set_yticklabels([f"{f}" for f in FRAMES])
    ax_speed.set_xlabel("GPU schneller als CPU (Faktor)")
    ax_speed.set_title("Beschleunigung", loc="left", pad=26)
    ax_speed.set_xlim(0, max(speedups) * 1.22)
    ax_speed.set_ylim(-0.6, len(FRAMES) - 1 + 0.75)
    ax_speed.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax_speed.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_speed.spines[spine].set_visible(False)

    fig.text(
        0.012,
        0.018,
        "Gemessen auf RX 9070 XT (gfx1201), ROCm 7.2.4 · CPU: Ryzen 9 5900X · "
        "RelWithDebInfo · bester von mehreren Läufen (warm) · "
        "max. Abweichung GPU vs. CPU ≈ 3–7·10⁻⁶",
        fontsize=9,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.subplots_adjust(wspace=0.28)

    out = Path(__file__).resolve().parents[2] / "docs" / "rocm-performance.png"
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
