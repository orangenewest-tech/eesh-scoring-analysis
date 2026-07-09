# ЭЕШ-scoring-anaysis

Reverse-engineering how the EEC turns raw ЭЕШ scores (А.Оноо) into the official
scaled scores (Х.Оноо, the 200-800 scale), using the full 2025 and 2026 public
results (260,319 student-subject records). Short version: in 19 of 20
subject-year cohorts it's a rank based inverse normal transform (midrank
percentile -> probit -> 500 + 100z, clipped to 200-800), reproduced to within
rounding (MAE ~0.3 points). The exception is Russian 2026, which silently
switched to the fixed linear rule `scaled = 100 + 7*raw`, giving that cohort a
mean scaled score of 569 while every other cohort sits at 500.

## layout

```
data/           eec_{year}_{subject}_areas_1_to_23.csv, one file per subject-year
results/2025/   everything generated for 2025 (pngs + summary csvs)
results/2026/   same for 2026
*.py            scripts, run them from this folder
```

The 2026 data was scraped with `get_data.py`; the 2025 data comes from a
Kaggle dataset by Gantugs Gantulga (same portal, same fields, English column
names) and was renamed to the 2026 column convention.

The big per-student `*_scaled_scores.csv` outputs are not committed, regenerate
them with the `make_*_scaled.py` scripts (seconds each).

## pipeline

`data/` holds both years and the scripts process every `eec_*.csv` they find,
so to reproduce the per-year outputs copy each year's files into its own
folder first and run e.g.
`python make_rank_scaled.py data2026 --out results/2026`. Steps:

1. `get_data.py` - scrapes list.eec.mn results for 10 subjects x 23 areas into data/
2. `graph_scores.py` - histograms of the raw (or `--col scaled`) distributions,
   annotated with n, mean, sd, skew, kurtosis
3. `shapiro_wilk.py` - Shapiro-Wilk + D'Agostino K2 normality tests per subject
4. one `make_*_scaled.py` + `graph_*_scaled.py` pair per candidate transformation:

| method | make | graph | verdict |
|---|---|---|---|
| rank based inverse normal | `make_rank_scaled.py` | `graph_rank_scaled.py` | MAE 0.2-0.4 pts, this is the one |
| box-cox + z | `make_boxcox_scaled.py` | `graph_boxcox_scaled.py` | MAE 2-27 pts |
| logit-normal | `make_logit_scaled.py` | `graph_logit_scaled.py` | MAE 5-30 pts |
| plain z-score | `make_zscore_scaled.py` | `graph_zscore_scaled.py` | MAE 9-45 pts |
| min-max linear | `make_linear_scaled.py` | `graph_linear_scaled.py` | way off (except russian 2026) |

5. `compare_models.py` - scores all five candidates against the official
   mapping (MAE / RMSE / MaxAD per distinct raw value) -> `model_comparison.csv`
6. `graph_boxcox_before_after.py` - raw vs box-cox transformed distributions
   with the fitted lambda per subject

The graph scripts show two panels per subject: the scaled distribution vs the
normal(500, 100) target, and computed-vs-official with max/mean |diff|. Dots on
the diagonal = the eec used that exact method.

## requirements

Python 3 with `requests`, `beautifulsoup4`, `numpy`, `pandas`, `scipy`,
`matplotlib` (`pip install -r requirements.txt`).
