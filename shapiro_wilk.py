# -*- coding: utf-8 -*-
# normality tests on raw scores (А.Оноо) per subject
# H0: scores come from a normal distribution, small p = reject
# 1. shapiro-wilk: the p-value approximation (Royston 1995) is only valid for
#    n <= 5000, so subjects with more students are tested on a random sample
# 2. d'agostino k2 (scipy normaltest): skew+kurtosis based, works on the full
#    cohort with no size limit, used as a cross-check
# writes results/<year>/shapiro_wilk.csv (separate file per year)
# run: python shapiro_wilk.py [folder] [--out folder]   (defaults: data -> results)

import argparse
import glob
import os
import re

import pandas as pd
from scipy import stats

RAW_COL = "А.Оноо"
MAX_N = 5000  # shapiro p-value approximation is unreliable above this
OUT_NAME = "shapiro_wilk.csv"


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

    rows = []
    for f in csv_files:
        m = re.match(r"eec_(\d{4})_([a-z]+)_", os.path.basename(f))
        if not m:
            continue
        year, subject = int(m.group(1)), m.group(2)

        df = pd.read_csv(f)
        if RAW_COL not in df.columns:
            print(f"  skipping {os.path.basename(f)}: no column '{RAW_COL}'")
            continue
        scores = pd.to_numeric(df[RAW_COL], errors="coerce").dropna()
        if len(scores) < 20:
            continue

        sample = scores.sample(min(len(scores), MAX_N), random_state=42)
        w, p = stats.shapiro(sample)
        k2, k2_p = stats.normaltest(scores)  # full cohort, no size limit

        rows.append({
            "subject": subject,
            "year": year,
            "n": len(scores),
            "n_tested": len(sample),
            "W": round(w, 4),
            "p_value": p,
            "K2": round(k2, 1),
            "K2_p_value": k2_p,
            "normal_at_0.05": (p > 0.05) and (k2_p > 0.05),
        })

    if not rows:
        print("No usable data found.")
        return

    result = pd.DataFrame(rows).sort_values(["year", "subject"])
    for year, group in result.groupby("year"):
        out_dir = os.path.join(args.out, str(year))
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, OUT_NAME)
        group.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"Saved {len(group)} rows to {os.path.abspath(out_path)}")

    print("\n", result.to_string(index=False))


if __name__ == "__main__":
    main()
