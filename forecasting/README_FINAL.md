# AeroDash final reproducible pipeline

Unzip into the existing AeroDash_Annual_Forecasting directory. Keep the cache and results.
The original quarter-hour training/evaluation is retained; the bearing unit patch is included.
No change to trained model families, targets, splits or hyperparameters. Publication plotting is new.

## Existing completed results (recommended)
```
source .venv_annual/bin/activate
python3 -u AeroDash_Final/plot_final_forecasts.py quarter_forecast_f_0nnqht
```
A completed results ZIP is also accepted instead of a directory. Outputs go to `paper_figures` inside the directory, or beside the ZIP. Use `--out-dir` for a different destination.
Default fixed display window is 1–7 November 2026 UTC. To change: `--start 2026-11-08 --days 7`. To create per-sensor plots for every sensor with matched data in that window, add `--all-sensors`. This generates many plots. Display sensor choice is based on the highest minimum matched count across 60, 120 and 180 min in the October selection period, with alphabetical tie-break. It does not select the lowest November error. Same sensor for all leads per pollutant. Gaps are not interpolated.

## Full rerun (only if needed)
```
bash AeroDash_Final/start_final.sh --fetch-weather
tail -f "$(ls -t final_run_*.log | head -1)"
```
Uses existing `data/archive` and the original settings. `run_final.py` runs training and plots after successful completion. See README_15MIN.md for model settings, smoke testing and dependencies. The new wrapper has not been run through full model training here; the plotting script was executed on the actual uploaded full results.

## Interpretation
Plots show actual quarter-ending mean concentrations and forecasts issued exactly 60, 120, or 180 minutes before the target, with 15-minute update frequency and assumed 15-minute availability delay. These are not hourly averaged concentrations. November is exploratory; reserve a new untouched period. All matched observations contribute to reported accuracy; illustrative time series use one validation-chosen sensor per pollutant. Do not infer network-wide reliability from a selected sensor. Sensor-averaged WAPE and pooled WAPE differ substantially for PM2.5 and PM10. All paired intervals are unadjusted. No future observed weather is used. Rainfall and solar radiation had zero usable test-period features in the supplied run.
