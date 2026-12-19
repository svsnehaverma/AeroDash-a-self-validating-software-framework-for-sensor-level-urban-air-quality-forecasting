# AeroDash Research

Research code accompanying the manuscript *AeroDash: a self-validating software framework for sensor-level urban air quality forecasting*. The archived experiments evaluate forecasts for PM1, PM2.5, PM10, PM 4, CO, NO, NOx, NO2 and O3, at 15-minute issue frequency. The paper emphasises exact 60-, 120- and 180-minute leads (the base experiment also runs 15 and 30 minutes).

This repository is the forecasting and experimental decision-layer extension of the [original AeroDash dashboard](https://github.com/svsnehaverma/AeroDash-A-Digital-Twin-Dashboard-for-City-Level-Air-Quality-Monitoring-and-Predictions). It is not a new deployment of that dashboard. The three main experiment scripts are preserved byte-for-byte from the archived source packages; their SHA-256 values match the saved run metadata. See [provenance](results/provenance.json).

## Explore AeroDash in your browser

[Open the interactive research dashboard](https://svsnehaverma.github.io/AeroDash-a-self-validating-software-framework-for-sensor-level-urban-air-quality-forecasting/) · [Viewer source](docs/index.html)

The demonstration follows the two-layer visual interface in Figure 3 of the manuscript, now using the **November 2026 exploratory evaluation** rather than the original 2025 forecasts.

- **Observation and spatial exploration:** select an individual sensor and pollutant, explore the training-period sensor coordinates, inspect the observed target history and view individual quarter-hour measurements.
- **Forecasting and self-validation:** explore all nine pollutants, exact 1-, 2- and 3-hour leads, the validation-weighted ensemble, its original empirical 90% intervals and all archived candidate models. The later aggregate validation, matched publication, fault and latency results are displayed separately.
- **Paper figures and data:** view all 27 main-result and supplementary figures (Figures 4–10 and S1–S20) and access the archived result tables. Export an individual sensor/lead series as CSV straight from the dashboard.

The browser data are derived from the user-supplied original completed forecast archive (`quarter_forecast_f_0nnqht.zip`, SHA-256 `7125be02027ee71414d02d33346d1c77c133597d7dd041ab0d84934af701043a`). The 27 compressed files represent 133 available sensor–pollutant streams across November's 2,880 quarter-hour target slots and three primary leads. Predictions and observations are rounded to three decimal places for web delivery; missing slots remain unavailable. These observations are the targets in the forecast archive, not a separately ingested raw-sensor dataset. The final validation archive (`research_final_gbzjbhs8.zip`, SHA-256 `3462b1aeccbb6870aed8e7e9d01dcd1ecad9b7e4b6895fe21cd2d914c5637dd8`) underpins the published aggregate decision-layer results. Individual final policy publication states are not reconstructed from aggregate values.

The demonstration uses historical results, not live telemetry or new model inference. Independent temporal validation and integration of the revised service with the live dashboard remain incomplete. GitHub Pages serves the interface without local installation.

## Repository contents

- `forecasting/`: download/preprocessing, joint forecasting, training and forecast plots, including persistence, Ridge, LightGBM, CNN-LSTM and TCN.
- `run_software_evaluation.py`: initial offline policy replay, ablation, coverage, uncertainty, fault and isolated component tests.
- `run_final_validation.py`: matched publication-budget comparison, adaptive intervals, repeated faults, real runtime residual Ridge refits and local HTTP/SQLite benchmark.
- `run_independent.py`: later complete-month protocol, not a completed independent evaluation.
- `latency_service.py`, `plot_validation.py`: local benchmark and validation figures.
- `test_runtime.py`, `test_final_validation.py`: synthetic causal-feedback, outage, exact-budget and training-guard checks.
- `results/`: selected derived summary tables, redacted run metadata and archive hashes for the completed runs; large prediction archives and raw observations are not bundled.
- `tools/`: convenience downloader and integrity checks.
- `docs/`: detailed archived experiment instructions; use the commands below for the repository layout.

## Setup (Linux)

Python 3.9.25 was recorded for both software replays. NumPy 2.0.2 and pandas 2.3.3 were recorded in the initial replay. The original full training dependency lock is not available. These requirements express the original supported ranges; record the exact installed versions when rerunning.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip freeze > environment-lock.local.txt
python -m unittest -v test_runtime test_final_validation
python tools/verify_release.py
```

For CPU-only replay of saved forecasts, use `requirements-replay.txt` instead of the full requirements. For GPU training, select PyTorch installation appropriate for the machine and document the environment.

## 1. Obtain data

Historical 15-minute archives: [Newcastle Urban Observatory](https://archive.newcastle.urbanobservatory.ac.uk/agg/900/). Follow the archive's data licence and access terms.

Use the existing cache or download January 2025 through November 2026 (23 months × nine pollutants = 207 required archives). No incomplete December data are substituted.

```bash
python tools/download_historical.py --data-dir data/archive
python tools/download_historical.py --data-dir data/archive --offline
```

Directory format: `data/archive/<pollutant>/<YYYY-MM>.zip` or `.csv` (PM 4 uses `PM_4`). Do not commit the cache. The aggregate-only download manifests and checksums in results identify the archived inputs; compare hashes against the reproduced data audit. Optional historical weather archives are fetched by the forecasting runner.

## 2. Train and evaluate the forecasting models

```bash
mkdir -p runs
python -u forecasting/run_15min.py --data-dir data/archive --smoke --out-dir runs/smoke
python -u forecasting/run_15min.py --data-dir data/archive --fetch-weather --out-dir runs/quarter_forecast
python -u forecasting/plot_final_forecasts.py runs/quarter_forecast --out-dir runs/forecast_figures
```

Training: 2025-01-01 through 2026-09-30; tuning: 2026-10-01–15; selection: 2026-10-16–23; interval calibration: 2026-10-24–31; exploratory test: November 2026 (UTC). Split targets do not cross stage boundaries. Measurement availability delay is 15 minutes. Training and target definitions are in [forecasting/README_15MIN.md](forecasting/README_15MIN.md).

The historical experiment used CPU, four threads, 120 trees, training stride 12, tune stride 4, evaluation stride 1, and the default neural trial list (not full grid). Weather retrieval was enabled. Smoke runs are only functionality checks; use empty output directories for full runs and verify SUCCESS.txt. Full training can require substantial RAM, CPU time and disk.

## 3. Reproduce software validation

Use a completed forecasting result directory or the original `quarter_forecast_f_0nnqht.zip` obtained from the authors (about 399 MB, not included in Git). These scripts require the full saved per-stream predictions, not the compact result summaries here.

```bash
python -u run_software_evaluation.py runs/quarter_forecast --out-dir runs/software_eval
python -u run_final_validation.py runs/quarter_forecast --smoke --out-dir runs/validation_smoke
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -u run_final_validation.py runs/quarter_forecast --out-dir runs/research_final
```

Complete runs yield SUCCESS.txt. See [software evaluation protocol](docs/software_evaluation.md) and [extended validation protocol](docs/research_validation.md). The saved runs are exploratory November evaluation; calibration updates and residual Ridge refit use only matured feedback. Synthetic faults alter policy inputs, not real sensor hardware. Local latency is not the deployed dashboard's full network latency.

## 4. Independent temporal evaluation (future work)

Only run on a **complete, genuinely unseen** calendar month after all archives are available. The preflight checks archive and source hashes. Do not tune from the new test month or claim subsequent data were previously unseen if they were inspected.

```bash
# Example for a completed, untouched December; run only after archive publication.
python -u run_independent.py runs/quarter_forecast \
  --test-start 2026-12-01 --test-end 2027-01-01 \
  --data-dir data/archive --out-dir runs/independent_dec2026 --preflight-only
# After confirming the period is unseen and preflight passes, repeat with
# --confirm-unseen instead of --preflight-only; add --fetch-new if necessary.
```

## Evidence, citation and licence

The scripts can regenerate analysis figures and tables; the exact final manuscript figure composition and original deployed dashboard source are not included. The full original result archives (and trained neural checkpoints within the forecasting archive) should be separately archived after checking redistribution permissions. Do not claim the entire deployed dashboard or complete independent test is reproduced by this repository.

See [results/README.md](results/README.md) for the summary selection and [CITATION.cff](CITATION.cff) for draft citation metadata. Confirm author attribution, ownership, data redistribution terms and the licence with all authors before making this code public; see [LICENSE_PENDING.md](LICENSE_PENDING.md).

Once approved, tag the exact revision (for example v1.0.0-paper), archive the release with a persistent DOI, and cite the release URL or DOI in the manuscript.
