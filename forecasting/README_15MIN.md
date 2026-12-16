# AeroDash: 15-minute quality-aware joint forecasting

## Run on the existing Newcastle server project

The ZIP contains a separate `AeroDash_15min/` directory. It will not overwrite the previous Python scripts, results, virtual environment or data. Extract it inside `/path/to/AeroDash-Research`.

```bash
cd /path/to/AeroDash-Research
unzip -o AeroDash_15min.zip
source .venv_annual/bin/activate
python3 -c 'import torch; print(torch.__version__)'
python3 -u AeroDash_15min/run_15min.py --smoke
bash AeroDash_15min/start_15min.sh --fetch-weather
# monitor the new unique log (Ctrl+C stops monitoring, not training)
tail -f "$(ls -t quarter_run_*.log | head -1)"
```

The smoke run uses two pollutants, up to two sensors, reduced sampling, two neural epochs and cached weather only. It is a functionality check, not an estimate of forecast performance. If the core packages are missing, install `python3 -m pip install -r AeroDash_15min/requirements_15min.txt`. If PyTorch is missing, use `python3 -m pip install 'torch>=2.2,<3' --index-url https://download.pytorch.org/whl/cpu` (or a CUDA installation appropriate to the server). The launcher starts a background server process, not a ChatGPT task.

## Data requirements

Original 207 monthly pollutant archives in `data/archive/<slug>/<YYYY-MM>.zip` or `.csv` (PM1, PM2.5, PM10, CO, PM_4, NO, NOx, NO2, O3; January 2025 to November 2026). The archive parser is copied from the previously successful nine-pollutant package, preserving its variable names, duplicate handling, suspect flag screening and negative-concentration screening. This code needs the original quarter-hour archives, **not** only the prior hourly result ZIP. Missing pollutant months stop execution; the inventory identifies them. Use `--data-dir /actual/path` if necessary. No December download is requested. Archive inputs are read-only; new files and SHA256 audits are written to a new unique output directory. Negative values/explicit suspect flags are excluded; extreme nonnegative pollution observations are retained. Duplicate quarter observations are averaged and counted. Mixed reported units stop execution. The script assumes the prior archive convention of UTC quarter start/end timestamps and equally spaced 15-minute aggregate means.

Weather is optional but requested for the new main experiment. `--fetch-weather` uses the existing archive downloader and attempts exact variable names Temperature, Humidity, Relative Humidity, Wind Speed, Wind Direction, Rainfall, Atmospheric Pressure, Solar Radiation (override via `--weather-vars 'Temperature' 'Wind Speed' ...`). Actual names/availability depend on monthly archive listings; missing optional weather files are reported, not filled with invented values. `weather_archive_inventory.csv`, `weather_download_manifest.csv` (when fetching), `weather_feature_coverage.csv` and metadata record what was loaded. Without `--fetch-weather`, cached weather is used if present. If no weather is available, the run explicitly reports pollution-only and omits the weather-specific tree. Existing external historical weather CSV may be supplied with `--weather-csv file.csv`: first required named column `available_at` (UTC timestamp when observations actually became available), other columns numeric; do not supply retrospectively revised forecasts or future measured weather. Weather archive observations are shifted by the assumed publication delay; external CSV uses its explicit available_at. Co-located observations are preferred, otherwise contemporaneous network medians; carry forward limited to 2 hours. Wind direction is encoded as sine/cosine of archived angle (degrees); negative temperatures are retained. No future observed weather is used. If archive data are unavailable, supply a verified source rather than treating this as a meteorology experiment.

## Chronological design

- Training: Jan 2025–Sep 2026 (21 months), only labels strictly before October 1.
- Oct 1–15: neural hyperparameter tuning and early stopping.
- Oct 16–23: ensemble weighting and model selection by sensor, pollutant and lead.
- Oct 24–31: empirical prediction interval calibration.
- Nov 2026: exploratory test; not independent confirmation, because November has already been examined repeatedly. Each split uses forecast origins within the split and all five target times strictly within the split. To confirm claims, lock model/configuration and evaluate a new untouched period in a subsequent extension.
- Exact 15, 30, 60, 120, 180-minute quarter-ending concentrations, forecasts updated every 15 minutes. These differ from the previous hourly mean target and issue frequency; don't compare raw errors directly as if identical. Default 15-minute observation availability delay (`--delay-quarters 1`); use `--delay-quarters 0` only as a documented idealised sensitivity. No future observations in features. Forecasts require at least 50% observed history in prior 24h and 7d plus a recent observation (carry at most 1h); coverage denominators include all training-roster scheduled origins.

## Models and tuning

Persistence, daily/weekly seasonal naive; global univariate/multivariate/spatial-quality LGBM, quality feature ablation, recency-weighted residual LGBM, residual weather LGBM if weather features exist, individual sensor Ridge residual model (explicit global fallback), joint CNN–LSTM and causal dilated residual TCN, validation-selected and validation-weighted models. LGBM uses direct target-specific and lead-specific fits. Neural networks share training across sensors and predict all requested pollutants and all five leads jointly; missing targets are masked and each pollutant is scaled by its causal trailing history. Both architectures begin at persistence through zero-initialised residual heads; prediction residual bounds are based only on training quantiles. Training targets are normalised per sensor and pollutant; neural tuning loss is a masked, pollutant-weighted normalised MAE. Model selection uses a different October segment and no test labels. The optional weather tree and residual no-weather tree have the same tree settings, enabling a weather ablation. Multivariate vs spatial-quality model differences isolate spatial features; spatial-quality vs without-quality differences assess the quality-feature block. Nearest three sensors measuring the pollutant are chosen using training-only coordinates; moving/unstable locations are excluded from the neighbour map. Missing coordinates disable spatial context for that sensor. Network-wide weather median is not a distance-based weather forecast. Drift, coverage, spike-to-history ratio are predictors, not proven sensor faults or corrected readings.

Default neural trial configurations (same for both architectures):

| Input window | Learning rate | Maximum epochs |
|---|---:|---:|
| 6h | 0.001 | 50 |
| 12h | 0.0005 | 100 |
| 24h | 0.001 | 100 |
| 48h | 0.0001 | 200 |

Early stopping patience 15 epochs; best tuning checkpoint restored. All trials use the same sampled training/tuning origin sets (default cap 12,000 training and 3,000 tuning origins across sensors; tree sampling default every 12 quarters). The trial design is a practical shortlist, not an independent factorial effect estimate. `--full-grid` evaluates 4 windows × 3 learning rates × 3 epoch caps per architecture (very expensive); `--max-epochs N` caps every trial; `--quick-neural` uses 6h/20 and 12h/40; `--max-neural-origins 30000` increases sampled origins; `--device cuda` if an appropriate GPU/PyTorch is available; `--no-neural` runs tree baselines only. Increasing epochs is not guaranteed to help. `neural_learning_curves.csv` and `neural_selected.csv` show validation behaviour and selected epoch. To isolate epoch effect, compare learning curves at the same window/rate or use the full grid. Default cap limits compute, not a promise of optimal accuracy. Neural input channels are compact historical pollutant/quality/spatial/weather/calendar channels; tree features additionally include lagged and rolling summaries.

## Outputs

`SUCCESS.txt` indicates completion; never interpret partial outputs as complete. `matched_summary.csv` provides sensor-balanced MAE, RMSE, WAPE, MASE, bias, pooled WAPE, persistence skill and coverage; sensor-level metrics in `sensor_summary.csv`; `neural_comparison.csv` shows direct CNN–LSTM vs TCN results; `paired_comparisons.csv` includes unadjusted sensor-bootstrap intervals vs persistence and CNN–LSTM vs TCN. Bootstrap treats sensors as clusters and does not account for all spatial dependence; treat as exploratory. `predictions_<pollutant>.csv.gz` includes exact origin/target, raw model forecasts, observed concentrations and 90% nominal empirical intervals (calibration uses Oct 24–31, sensor-specific if sufficient otherwise pooled normalised error). `interval_coverage.csv` reports actual coverage/width; temporal dependence and drift mean no guaranteed 90% coverage. `quality_stratified.csv` compares errors for high current/history ratios (>=5, diagnostic only) and other/missing. `neural_selected.csv`, learning curves, checkpoints, `training_log.csv`, `coverage.csv`, inventory, coordinates, neighbour list and units document execution. Figures: `quarter_MAE` and `quarter_WAPE` as PNG/PDF. All models score the same observed eligible rows per pollutant and lead; missing actuals are not imputed. Coverage is reported separately. Models with missing features retain explicit missing indicators or native LightGBM handling. Ridge fallback is recorded. Forecast origin rows and paired intervals are not independent due to overlap.

## Verification

Python compilation and end-to-end synthetic smoke test (two pollutants, two sensors, 23 monthly files each, temperature and wind direction, two epochs per neural model) passed. Both architectures, tree and local models, weather/spatial processing, calibration and figures completed. The real full nine-pollutant quarter-hour data and weather archive availability were not available to test in the development environment. No empirical gain is claimed from the synthetic test. The script does not repair or calibrate sensor hardware, and the final independent temporal evaluation remains a separate task.
