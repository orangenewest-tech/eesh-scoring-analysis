# -*- coding: utf-8 -*-
# makes rank_scaled_scores.csv, every student with a rank based normalized score
# (this seems to be the method the eec actually uses for most subjects)
# steps per subject:
#   1. percentile of each raw score = (count below + half of ties) / n
#   2. z = inverse normal cdf of the percentile
#   3. scaled = 500 + 100*z, clip to 200-800 (same scale as Х.Оноо)
# run: python make_rank_scaled.py [folder] [--out folder]   (defaults: data -> results)

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

RAW_COL = "А.Оноо"
SCALED_COL = "Х.Оноо"
OUT_NAME = "rank_scaled_scores.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default="data")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    csv_files = sorted(f for f in glob.glob(os.path.join(args.folder, "eec_*.csv"))
                       if not f.endswith("_boxcox.csv"))
    if not csv_files:
        print(f"No eec_*.csv files found in {os.path.abspath(args.folder)}")
        return

    chunks = []
    for f in csv_files:
        m = re.match(r"eec_(\d{4})_([a-z]+)_", os.path.basename(f))
        if not m:
            continue
        year, subject = int(m.group(1)), m.group(2)

        df = pd.read_csv(f)
        if RAW_COL not in df.columns:
            print(f"  skipping {os.path.basename(f)}: no column '{RAW_COL}'")
            continue
        raw = pd.to_numeric(df[RAW_COL], errors="coerce")
        keep = raw.notna()
        if keep.sum() < 20:
            continue

        scores = raw[keep].to_numpy(dtype=float)
        n = len(scores)
        sorted_scores = np.sort(scores)
        below = np.searchsorted(sorted_scores, scores, side="left")
        tied = np.searchsorted(sorted_scores, scores, side="right") - below
        pct = (below + 0.5 * tied) / n
        z = stats.norm.ppf(np.clip(pct, 1e-9, 1 - 1e-9))
        scaled = np.clip(500 + 100 * z, 200, 800)

        out = pd.DataFrame({
            "subject": subject,
            "year": year,
            "area": df.loc[keep, "Area"].values if "Area" in df.columns else np.nan,
            "raw": scores,
            "official_scaled": pd.to_numeric(df.loc[keep, SCALED_COL], errors="coerce").values
                               if SCALED_COL in df.columns else np.nan,
            "percentile": np.round(pct * 100, 2),
            "z": np.round(z, 4),
            "rank_scaled": np.round(scaled, 1),
        })
        chunks.append(out)
        print(f"{subject} {year}: n={n:,}")

    if not chunks:
        print("No usable data found.")
        return

    combined = pd.concat(chunks, ignore_index=True)
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, OUT_NAME)
    combined.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(combined):,} rows to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
