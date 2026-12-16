# AeroDash final validation extension — version 2.0

## Start here

This extension preserves the original nine-pollutant, 15-minute forecasting code and the first software evaluation. It reads the completed `quarter_forecast_f_0nnqht` **forecast results**, not the previous `software_eval_6ks36e8j` summary directory. The source can be the extracted folder or its ZIP. No previous output is overwritten, no raw archive downloads are needed for the November replay, and no new base forecasting families are added.

From the existing server directory:

```bash
cd /path/to/AeroDash-Research
unzip -o AeroDash_Research_Final.zip
source .venv_annual/bin/activate
python3 AeroDash_Research_Final/test_final_validation.py
python3 -u AeroDash_Research_Final/run_final_validation.py quarter_forecast_f_0nnqht --smoke
bash AeroDash_Research_Final/start_final_validation.sh quarter_forecast_f_0nnqht
tail -f "$(ls -t research_final_run_*.log | head -1)"
```

If only the source ZIP is present, substitute `quarter_forecast_f_0nnqht.zip` for the folder. Smoke tests two sensors of the first selected pollutant and one fault schedule. To pilot full CO and O3 cohorts add `--variables CO O3`. The complete experiment covers all nine pollutants and exact 60, 120, 180 minute leads. `--skip-faults` and `--skip-latency` are diagnostic options, not the complete protocol. New results go to `research_final_*` (or `--out-dir` if empty). Wait for `SUCCESS.txt`. `Ctrl+C` stops monitoring the log, not the background process. Do not launch duplicate experiments. Only NumPy, pandas, matplotlib and Python stdlib are needed for the replay; the existing forecasting dependencies are required for independent refitting.

## What is evaluated

### 1. Equivalent-coverage gating

For each sensor/pollutant/lead, compute the original MAPE, WAPE, adaptive risk, uncertainty-aware and fallback scores using only causal, matured feedback. Use the common eligible rows with finite scores/predictions across methods. Exact retrospective rankings publish `floor(q*N)` rows for each method at q=25,50,75,90%; rank scores only, not actual outcomes. The accepted observations can differ; this is a selective risk comparison, not identical-target model accuracy or an online policy. Report both pooled and sensor-averaged MAE and pooled WAPE, actual scored coverage, common support and all-scheduled coverage. A separate prospective comparison freezes thresholds from October calibration quantiles; its realised November coverage may differ from q. MAPE near-zero exclusions and sparse feedback can reduce common support. Bootstrap sensor differences are descriptive, unadjusted and on accepted subsets; common atmospheric events can cause dependence. Do not select a final policy from November then claim that November confirms it.

### 2. Adaptive prediction intervals

Recompute causal predictions with the original runtime candidate scoring and selection prior, only after selection ends. Calibrate the absolute residual / causal scale of the adaptive blend on Oct 24–31, with finite-sample empirical 90% quantile; at least 96 calibration scores per stream are required. Rolling calibration updates every 4h using a trailing 7-day window of **matured** residuals (target time + assumed measurement delay), reverting to frozen October calibration when insufficient. Include O3 and CO as prespecified calibration outcomes, interval width and interval score, not just coverage. Report unavailable intervals through counts; do not silently count missing intervals as successful. Compare frozen, rolling, original and conditional fallback coverage. The updated blend including the runtime-refitted Ridge also receives separate frozen and rolling calibration. No claim of distribution-free 90% coverage for dependent time series; widening intervals trades sharpness for coverage.

### 3. Repeated fault injection

45 independent scenarios: five fault types (ensemble outage, telemetry outage, all forecasts unavailable, two-hour feedback delay, artificial doubling of target concentration) × dates day 4, 10, 20 × durations 2, 12, 24h. Each starts from clean replay history; the scenarios do not accumulate. Seven original publication policies. Pre-event 24h, event, post-event 24h summaries, availability, accuracy, recovery to first eligible publication and alarm incidence. Compare detector incidence to clean replay at identical times; an alarm is not necessarily a true physical drift. New dates/durations can be specified explicitly, but use the default for paper comparisons. When no eligible post-event forecast is published within 24h, recovery is censored. Faults simulate policy input outages/feedback changes, not real cloud outages or model feature corruption. All-model and telemetry failures must suppress publication. Synthetic target shifts leave candidate input features unchanged and should be described as a feedback-distribution stress test.

### 4. Actual automatic refitting and promotion

The original full trained tree feature matrices and fitted LightGBM estimators are not present in the saved prediction ZIP. Instead, use the **already existing Ridge model family** to implement a refittable sensor/pollutant/lead residual forecasting component using archived causal issue-time features (latest concentration, daily/weekly seasonal deviation, hour and quality ratio). This is a new runtime configuration, not a new model family and not refitting the original full Local_Ridge, CNN-LSTM or TCN. Initial Ridge fit uses matured selection-period labels only (minimum 96), regularised normalised residual with training quantile clipping. When insufficient, fallback to persistence is identified in `initial_fit`.

Every 4h, check trailing 48h of matured shadow residuals; drift threshold is 1.5× the October-calibration 80th percentile of normalised recent errors. After a trigger and 24h cooldown, actually solve a new regularised Ridge fit on the previous 7 days of available feedback excluding the most recent 24h. Require at least 96 fitting and 48 chronological holdout points. Promote only when normalised holdout MAE is at least 2% below the incumbent; otherwise retain incumbent. Log training/holdout availability timestamps, counts, actual fit time, losses, coefficient change and outcome. The holdout is a causal promotion guard, not an independent test. The new predictor participates in an adaptive blend with candidate scores based on matured predictions; compare to the same blend with frozen Ridge and without Ridge. The Ridge prior is the original ensemble selection prior, fixed before calibration. Evaluate all compared models on identical finite targets. Report frozen and refitted Ridge, original ensemble, adaptive ensemble, adaptive + frozen and adaptive + refitted Ridge. Clean and one predeclared shift (day 10, 12h) tested. Post-fault risk recovery: first sustained 4h below a model-specific October risk threshold, censor if not attained. Promotion and resumption do not guarantee accuracy improves; inspect post24h/post72h results. This is actual model fitting in offline replay, not live production retraining or recovery of the original neural/tree models.

### 5. Latency

A local loopback HTTP service consumes real archived feature snapshots and saved candidate outputs, performs **actual Ridge inference**, weighted candidate decisions, SQLite transaction and GET retrieval; records client roundtrip, JSON/ingestion, inference, policy, commit/read stage durations, peak process RSS, 10 measured repetitions after warmup at 10/50/133/500/1000 streams, three leads per stream. Workloads beyond available feature snapshots replicate them, and snapshots are not necessarily simultaneous. This is a real local prototype path, **not** the deployed dashboard, external API/network, raw archive preprocessing or full neural/LightGBM inference. The candidate blend uses pre-test prior scores for repeatable service timing. To demonstrate real production end-to-end latency, instrument your deployed application's ingestion, feature generation, all model inference, database, API and browser rendering; compare against the 900-second update budget. The independent forecasting runner also times actual archive loading, feature generation, neural fit/predict, pollutant fit/score, and LightGBM fit/predict batches. Batch timings are not per-cycle production timings.

## Independent temporal evaluation — do not run on incomplete December

As of 15 December 2026, the full December 2026 month has not finished. Once it ends AND official monthly archives are available, use December only if none of its results were used in development; otherwise select a later untouched month. The runner rejects a future end date, incomplete calendar month date ranges, missing required pollutant archives, changed historical archive SHA256, changed bundled forecasting source hash, changed feature names/units/roster. `--fetch-new` fetches only completed new monthly archives, no recent API fallback or alteration to cached historical files. Optional weather missingness and actual new-month daily/quarter observation coverage must still be reported and checked; archive presence does not prove complete telemetry. The original forecast weights are not saved for all models; the wrapper refits the exact original protocol using the fixed historical training, tuning, selection and calibration periods. No December label is used in initial fitting/tuning; the subsequent runtime replay updates only with matured feedback, as prespecified. Only `--confirm-unseen` if this is true.

After 1 January 2027, and after archive publication:

```bash
bash AeroDash_Research_Final/start_independent.sh quarter_forecast_f_0nnqht \
 --test-start 2026-12-01 --test-end 2027-01-01 \
 --out-dir independent_dec2026 --fetch-new --confirm-unseen
```

Optional preflight-only with the same date arguments and `--preflight-only` instead of `--confirm-unseen`. Run the final validation on the new result after its `SUCCESS.txt`:

```bash
bash AeroDash_Research_Final/start_final_validation.sh independent_dec2026
```

Do not tune thresholds from the independent results. Preserve script hashes and freeze a primary policy before evaluating it. Report all opportunities, not just accepted forecasts. The independently refitted model may differ numerically from the historical model due to library/hardware differences. The full independent runner has not yet been exercised on real complete new-month archives.

## Main outputs

- `coverage_matched.csv`, `coverage_sensor.csv`, `coverage_paired_comparisons.csv`: equal-budget and frozen-threshold comparisons.
- `adaptive_interval_summary.csv`, `adaptive_interval_sensor.csv`: coverage, sample counts, width, interval score (including O3 and runtime-refitted blend).
- `repeated_fault_summary.csv`, `repeated_fault_sensor.csv`, `drift_alarm_comparison.csv`: repeated stress tests and shared detector comparisons. Alarm counts repeat across policy rows; use the deduplicated detector table.
- `retraining_events.csv`, `retraining_summary.csv`, `retraining_sensor.csv`, `retraining_recovery.csv`: actual model refits, promotion, matched performance and recovery. The event file is absent if no attempts occurred.
- `latency_cycles.csv`, `latency_summary.csv`: local service roundtrip and resource measurements.
- `baseline_reproduction.csv`: original benchmark count and sensor-mean MAE; strict in non-smoke runs. `metadata.json`: exact settings, source metadata and script hash.
- Figures: `Fig_equal_coverage_1h/2h/3h`, `Fig_adaptive_interval_coverage`, `Fig_retraining_skill`, `Fig_repeated_faults`, `Fig_local_latency`, each PDF and PNG. The existing `forecasting/plot_final_forecasts.py` can reproduce observed-vs-predicted plots. The previous software evaluation script remains included for reproducibility.

## Verification performed at packaging

Ten automated tests passed (five original, five new). A full-cohort CO/O3 pilot on the actual saved November results ran all nine fault schedules, all five fault types, all seven policies, interval calibration, actual runtime refits, plots and local HTTP/SQLite tests. Six original benchmarks reproduced exactly in counts and within 8.1e-8 MAE; exact coverage budgets were identical across methods. O3 rolling adaptive interval coverage approximately 88% vs 76% original (wider intervals). 827 actual Ridge refit attempts across clean and one synthetic shift in this two-pollutant pilot: 233 promoted, 580 rejected and 14 insufficient-feedback; these are event counts, not number of unique sensors. The final additional coverage denominator/paired reporting was smoke-tested. December runner rejected an unfinished month; complete independent evaluation and all-nine-pollutant full replay remain for the server. Local latency measurements are environment-specific. No accuracy gains are guaranteed.
