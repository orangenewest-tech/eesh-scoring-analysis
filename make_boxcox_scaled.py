# -*- coding: utf-8 -*-
# makes boxcox_scaled_scores.csv, every student with a box-cox scaled score
# steps per subject:
#   1. shift raw score by 1 if there are zeros (boxcox needs positive)
#   2. fit boxcox lambda
#   3. z score the transformed values
#   4. scaled = 500 + 100*z, clip to 200-800 (same scale as Х.Оноо)
# run: python make_boxcox_scaled.py [folder] [--out folder]   (defaults: data -> results)

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

RAW_COL = "А.Оноо"
SCALED_COL = "Х.Оноо"
OUT_NAME = "boxcox_scaled_scores.csv"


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
        shift = 1.0 - scores.min() if scores.min() <= 0 else 0.0
        transformed, lam = stats.boxcox(scores + shift)
        z = (transformed - transformed.mean()) / transformed.std(ddof=1)
        scaled = np.clip(500 + 100 * z, 200, 800)

        out = pd.DataFrame({
            "subject": subject,
            "year": year,
            "area": df.loc[keep, "Area"].values if "Area" in df.columns else np.nan,
            "raw": scores,
            "official_scaled": pd.to_numeric(df.loc[keep, SCALED_COL], errors="coerce").values
                               if SCALED_COL in df.columns else np.nan,
            "boxcox_value": np.round(transformed, 4),
            "z": np.round(z, 4),
            "boxcox_scaled": np.round(scaled, 1),
        })
        chunks.append(out)
        print(f"{subject} {year}: n={len(out):,}  lambda={lam:.3f}  shift={shift:g}")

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
