# -*- coding: utf-8 -*-
# graphs linear_scaled_scores.csv (run make_linear_scaled.py first)
# left panel = histogram of linear scaled scores vs the normal(500,100) target
#              (linear scaling keeps the original shape so expect a bad fit)
# right panel = linear scaled vs the official Х.Оноо to see how close they are
# run: python graph_linear_scaled.py [folder]   (default: results)

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

IN_NAME = "linear_scaled_scores.csv"

# colors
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


def plot_distribution(ax, scaled, title):
    ax.hist(scaled, bins=30, density=True, color=BAR,
            edgecolor=SURFACE, linewidth=0.5, zorder=2)
    x = np.linspace(200, 800, 300)
    ax.plot(x, stats.norm.pdf(x, 500, 100), color=CURVE, linewidth=2, zorder=3)
    ax.set_title(title, fontsize=9.5, color=INK, fontweight="bold", loc="left")
    ax.text(0.98, 0.95,
            f"n = {len(scaled):,}\nmean = {scaled.mean():.0f}\nsd = {scaled.std(ddof=1):.0f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color=MUTED, linespacing=1.5, zorder=4,
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
    ax.set_xlim(180, 820)
    style_axes(ax)


def plot_comparison(ax, df, title):
    per_raw = df.groupby("raw")[["linear_scaled", "official_scaled"]].mean()
    ax.plot([200, 800], [200, 800], color=GRID, linewidth=1, zorder=1)
    ax.scatter(per_raw["official_scaled"], per_raw["linear_scaled"],
               s=12, color=BAR, zorder=2)
    diff = (per_raw["linear_scaled"] - per_raw["official_scaled"]).abs()
    ax.set_title(title, fontsize=9.5, color=INK, fontweight="bold", loc="left")
    ax.text(0.98, 0.05, f"max |diff| = {diff.max():.0f}\nmean |diff| = {diff.mean():.1f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, color=MUTED, linespacing=1.5, zorder=4,
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
    ax.set_xlabel("official scaled", fontsize=8, color=MUTED)
    ax.set_ylabel("linear scaled", fontsize=8, color=MUTED)
    style_axes(ax)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default="results")
    args = parser.parse_args()

    in_path = os.path.join(args.folder, IN_NAME)
    if not os.path.exists(in_path):
        print(f"{in_path} not found, run make_linear_scaled.py first.")
        return
    df = pd.read_csv(in_path)

    subjects = sorted(df["subject"].unique())
    n = len(subjects)
    rows = -(-n // 2)
    fig, axes = plt.subplots(rows, 4, figsize=(20, 3.6 * rows))
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_2d(axes)

    for i, subject in enumerate(subjects):
        sub = df[df["subject"] == subject]
        year = sub["year"].iloc[0]
        label = f"{subject.capitalize()} {year}"
        row, pair = divmod(i, 2)
        plot_distribution(axes[row, pair * 2], sub["linear_scaled"],
                          f"{label} - linear scaled")
        plot_comparison(axes[row, pair * 2 + 1], sub, f"{label} - vs official")
    for j in range(n, rows * 2):
        row, pair = divmod(j, 2)
        axes[row, pair * 2].axis("off")
        axes[row, pair * 2 + 1].axis("off")

    fig.suptitle("Min-max linear scaled scores (200 + 600*(raw-min)/(max-min)), "
                 "blue = students, red = target normal(500, 100)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    out_path = os.path.join(args.folder, "linear_scaled_graphs.png")
    plt.savefig(out_path, dpi=150, facecolor=SURFACE)
    print(f"Saved plot to {os.path.abspath(out_path)}")
    plt.show()


if __name__ == "__main__":
    main()
