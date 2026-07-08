# -*- coding: utf-8 -*-
# compares the five candidate scaled scores against the official Х.Оноо
# the official scaled score is a deterministic function of the raw score
# within a cohort, so the comparison is done per distinct raw value:
#   MAE   = mean |model(r) - official(r)| over distinct raw values r
#   RMSE  = sqrt of mean squared deviation
#   MaxAD = worst single deviation
# writes model_comparison.csv into the given results folder
# run: python compare_models.py [folder]   (default: results, expects the
#      *_scaled_scores.csv files made by the make_*_scaled.py scripts)

import argparse
import os

import numpy as np
import pandas as pd

MODELS = {
    "zscore": ("zscore_scaled_scores.csv", "zscore_scaled"),
    "linear": ("linear_scaled_scores.csv", "linear_scaled"),
    "logit": ("logit_scaled_scores.csv", "logit_scaled"),
    "boxcox": ("boxcox_scaled_scores.csv", "boxcox_scaled"),
    "rank": ("rank_scaled_scores.csv", "rank_scaled"),
}
OUT_NAME = "model_comparison.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default="results")
    args = parser.parse_args()

    rows = []
    for model, (fname, col) in MODELS.items():
        path = os.path.join(args.folder, fname)
        if not os.path.exists(path):
            print(f"  skipping {model}: {path} not found")
            continue
        df = pd.read_csv(path)

        # official and model scores are both constant within a raw value,
        # so the per-raw mean just recovers those constants
        per_raw = (df.groupby(["subject", "year", "raw"])
                     [[col, "official_scaled"]].mean().reset_index())
        per_raw["diff"] = per_raw[col] - per_raw["official_scaled"]

        for (subject, year), g in per_raw.groupby(["subject", "year"]):
            rows.append({
                "subject": subject,
                "year": year,
                "model": model,
                "n_raw_values": len(g),
                "MAE": round(g["diff"].abs().mean(), 2),
                "RMSE": round(np.sqrt((g["diff"] ** 2).mean()), 2),
                "MaxAD": round(g["diff"].abs().max(), 1),
            })

    if not rows:
        print("No usable data found.")
        return

    result = pd.DataFrame(rows).sort_values(["year", "subject", "model"])
    out_path = os.path.join(args.folder, OUT_NAME)
    result.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(result)} rows to {os.path.abspath(out_path)}\n")

    # compact view: MAE per subject-year with one column per model
    pivot = result.pivot_table(index=["year", "subject"], columns="model",
                               values="MAE")[list(MODELS)]
    print(pivot.round(2).to_string())


if __name__ == "__main__":
    main()
