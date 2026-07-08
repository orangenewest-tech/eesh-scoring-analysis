# -*- coding: utf-8 -*-
# histograms of eec scores + normal curve on top to see how normal they look
# run: python graph_scores.py            (uses А.Оноо, reads data/, saves to results/)
#      python graph_scores.py --col scaled   (uses Х.Оноо)

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

SCORE_COLS = {"raw": "А.Оноо", "scaled": "Х.Оноо"}

# colors
SURFACE = "#fcfcfb"
BAR = "#2a78d6"
CURVE = "#e34948"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
MUTED = "#898781"
INK = "#0b0b0b"


def load_scores(csv_path, score_col):
    df = pd.read_csv(csv_path)
    if score_col not in df.columns:
        print(f"  skipping {os.path.basename(csv_path)}: no column '{score_col}'")
        return None
    scores = pd.to_numeric(df[score_col], errors="coerce").dropna()
    return scores if len(scores) >= 20 else None


def subject_label(fname):
    m = re.match(r"eec_(\d{4})_([a-z]+)_", fname)
    if m:
        return f"{m.group(2).capitalize()} {m.group(1)}"
    return fname.replace(".csv", "")


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_one(ax, scores, title):
    mean, sd = scores.mean(), scores.std()
    n = len(scores)

    ax.hist(scores, bins=30, density=True, color=BAR,
            edgecolor=SURFACE, linewidth=0.5, zorder=2)

    x = np.linspace(scores.min(), scores.max(), 300)
    ax.plot(x, stats.norm.pdf(x, mean, sd), color=CURVE, linewidth=2, zorder=3)

    # shapiro maxes out at 5000 values
    sample = scores.sample(min(n, 5000), random_state=42)
    _, shapiro_p = stats.shapiro(sample)

    ax.set_title(title, fontsize=10, color=INK, fontweight="bold", loc="left")
    ax.text(0.98, 0.95,
            f"n = {n:,}\nmean = {mean:.1f}\nsd = {sd:.1f}\n"
            f"skew = {stats.skew(scores):.2f}\nkurt = {stats.kurtosis(scores):.2f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color=MUTED, linespacing=1.5, zorder=4,
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
    style_axes(ax)
    return {"n": n, "mean": mean, "sd": sd,
            "skewness": stats.skew(scores),
            "kurtosis": stats.kurtosis(scores), "shapiro_p": shapiro_p}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default="data")
    parser.add_argument("--col", choices=["raw", "scaled"], default="raw")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    score_col = SCORE_COLS[args.col]
    csv_files = sorted(glob.glob(os.path.join(args.folder, "eec_*.csv")))
    if not csv_files:
        print(f"No eec_*.csv files found in {os.path.abspath(args.folder)}")
        return

    results = []
    for f in csv_files:
        scores = load_scores(f, score_col)
        if scores is not None:
            results.append((subject_label(os.path.basename(f)), scores))

    if not results:
        print("No usable data found.")
        return

    cols = 3
    rows = -(-len(results) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows))
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes).flatten()

    summary = []
    for ax, (title, scores) in zip(axes, results):
        info = plot_one(ax, scores, title)
        info["subject"] = title
        summary.append(info)
    for ax in axes[len(results):]:
        ax.axis("off")

    fig.suptitle(f"EEC score distributions ({score_col}), blue = scores, "
                 f"red = normal curve with same mean/sd",
                 fontsize=12, color=INK, x=0.01, ha="left")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"score_distributions_{args.col}.png")
    plt.savefig(out_path, dpi=150, facecolor=SURFACE)
    print(f"Saved plot to {os.path.abspath(out_path)}")

    df = pd.DataFrame(summary)[["subject", "n", "mean", "sd", "skewness", "kurtosis", "shapiro_p"]]
    print("\n", df.round(3).to_string(index=False))

    plt.show()


if __name__ == "__main__":
    main()
