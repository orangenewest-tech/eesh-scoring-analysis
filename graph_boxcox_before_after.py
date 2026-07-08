# -*- coding: utf-8 -*-
# makes boxcox_before_after_raw.png: raw vs box-cox transformed distribution
# per subject, with fitted lambda and skew annotated on each panel
# style copied from graph_scores.py, transform copied from make_boxcox_scaled.py
# run: python graph_boxcox_before_after.py [folder] [--out folder]   (defaults: data -> results)

import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RAW_COL = "А.Оноо"

SURFACE = "#fcfcfb"
BAR = "#2a78d6"
CURVE = "#e34948"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
MUTED = "#898781"
INK = "#0b0b0b"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_hist(ax, values, title, note):
    mean, sd = values.mean(), values.std(ddof=1)
    ax.hist(values, bins=30, density=True, color=BAR,
            edgecolor=SURFACE, linewidth=0.5, zorder=2)
    x = np.linspace(values.min(), values.max(), 300)
    ax.plot(x, stats.norm.pdf(x, mean, sd), color=CURVE, linewidth=2, zorder=3)
    ax.set_title(title, fontsize=10, color=INK, fontweight="bold", loc="left")
    ax.text(0.98, 0.95, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color=MUTED, linespacing=1.5, zorder=4,
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
    style_axes(ax)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default="data")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    csv_files = sorted(f for f in glob.glob(os.path.join(args.folder, "eec_*.csv"))
                       if not f.endswith("_boxcox.csv"))
    subjects = []
    for f in csv_files:
        m = re.match(r"eec_(\d{4})_([a-z]+)_", os.path.basename(f))
        if not m:
            continue
        label = f"{m.group(2).capitalize()} {m.group(1)}"
        raw = pd.to_numeric(pd.read_csv(f)[RAW_COL], errors="coerce").dropna()
        if len(raw) < 20:
            continue
        scores = raw.to_numpy(dtype=float)
        shift = 1.0 - scores.min() if scores.min() <= 0 else 0.0
        transformed, lam = stats.boxcox(scores + shift)
        subjects.append((label, scores, transformed, lam))

    rows = len(subjects) // 2 + len(subjects) % 2
    fig, axes = plt.subplots(rows, 4, figsize=(5.0 * 4, 3.4 * rows))
    fig.patch.set_facecolor(SURFACE)
    axes = axes.flatten()

    for i, (label, scores, transformed, lam) in enumerate(subjects):
        plot_hist(axes[2 * i], scores, f"{label} - original",
                  f"skew = {stats.skew(scores):.2f}")
        plot_hist(axes[2 * i + 1], transformed, f"{label} - Box-Cox",
                  f"lambda = {lam:.2f}\nskew = {stats.skew(transformed):.2f}")
    for ax in axes[2 * len(subjects):]:
        ax.axis("off")

    fig.suptitle(f"Box-Cox transformation of EEC scores ({RAW_COL}), "
                 f"blue = scores, red = normal curve with same mean/sd",
                 fontsize=12, color=INK, x=0.01, ha="left")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "boxcox_before_after_raw.png")
    plt.savefig(out_path, dpi=150, facecolor=SURFACE)
    print(f"Saved plot to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
