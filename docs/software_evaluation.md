# AeroDash: software evaluation and runtime self-validation

## Purpose
This is a separate, non-destructive extension of the final 15-minute forecasting pipeline. It operates on the saved model predictions, not on future labels at issue time. It covers all nine pollutants and exact 60/120/180-minute leads. No baseline retraining or historical downloads are required for the software replay.

### Run on the Newcastle server
From `/path/to/AeroDash-Research`:

```bash
unzip -o AeroDash_Software_Evaluation.zip
source .venv_annual/bin/activate
python3 AeroDash_Software_Evaluation/test_runtime.py
python3 -u AeroDash_Software_Evaluation/run_software_evaluation.py quarter_forecast_f_0nnqht --smoke
bash AeroDash_Software_Evaluation/start_software_evaluation.sh quarter_forecast_f_0nnqht
tail -f "$(ls -t software_eval_run_*.log | head -1)"
```
The source can also be `quarter_forecast_f_0nnqht.zip` (no extraction needed). For a single-pollutant pilot add `--variables CO`. Smoke uses two sensors of the first selected pollutant, and is not scientific evidence. Outputs use a new `software_eval_*` directory. The smoke and single-pollutant scope only restrict the replay; copied model-comparison, interval and ablation tables cover the full source. For reproducibility do not edit source files. Keep previous results. Optional `--save-decisions` stores detailed per-forecast decisions for all scenarios; these can be very large, so it is off by default. The default full replay runs every scenario for every stream and may be computationally intensive. Dependencies for replay: existing Python 3.9+, numpy, pandas, matplotlib. No Torch required for replay.

## Algorithm 1: forecasting (existing final pipeline)
Retained in `forecasting/`: the final 15-minute forecasting scripts, plotting program, and original methodology. The 9 pollutants, training dates, models, features, and wind bearing fix are unchanged. Source forecasts comprise selection, calibration and test rows; output includes all input-eligible forecasts, even where targets are missing. See `forecasting/README_15MIN.md` for forecast model definitions. No extra model families are introduced. To regenerate concentration plots:

```bash
python3 AeroDash_Software_Evaluation/forecasting/plot_final_forecasts.py quarter_forecast_f_0nnqht
```

## Algorithm 2: causal self-validation
For every sensor, pollutant and exact lead:
1. At each issue time, score previously issued *shadow* model forecasts only if their target time plus the assumed 15-minute measurement delay is at or before the issue time. Keep a trailing 48-hour window of matured feedback (by availability timestamp). Require 48 usable feedback pairs for recent metrics. Missing targets are never imputed. MAPE excludes absolute targets <=1e-8 and requires 48 nonzero pairs. WAPE uses sum absolute errors / sum absolute observations, and is undefined for zero denominator.
2. Learn a separate 80th-percentile recent normalised MAE threshold from October 24–31 calibration; learn the 80th-percentile normalised interval-width threshold on the same calibration segment. The scale is the saved causal recent concentration scale. Thresholds are frozen before November; 80th percentile is a prespecified research design, not a guaranteed 80% publication rate or a regulatory standard. No test labels are used for threshold selection. The existing empirical 90% intervals use October calibration residuals, so the calibration width threshold is descriptive; test evaluation remains separate.
3. Maintain recent normalised errors for candidate models (ensemble, persistence, residual/multivariate/weather trees and neural models if present). Shrink recent scores toward October 16–23 model losses (80% recent, 20% prior); when recent feedback is missing, use the October prior. Weight eligible candidates by exp[-5(score-best)/max(best,0.01)] and normalise. This is runtime ensemble adaptation, not base model refitting. The dominant candidate is logged; the forecast is a blend, not the dominant candidate alone.
4. Publish, abstain or switch to the adaptive blend. When telemetry is stale or all candidate forecasts are missing, suppress every policy. A quality ratio >=5 is a potential anomaly, not evidence of a defective sensor. The adaptive gated policy requires recent ensemble feedback, a calibrated threshold, a finite quality value and a competitive candidate score. The candidate score is a proxy for ensemble risk, not a certified error bound. A drift alarm is raised when recent normalised ensemble MAE exceeds 1.5 times the calibrated threshold. Log one retraining request on entry into alarm; this does **not** launch or complete base-model retraining. All candidate predictions are shadow-logged even if not published, except during injected unavailability.
5. Export per-policy accuracy and publication availability, interval coverage, events and fault recovery. Compare matched accepted targets to original ensemble and persistence; do not interpret a gated policy's lower accepted-set MAE as an improvement on every target.

### Seven policy comparisons
- `publish_all`: original frozen validation ensemble (all eligible inputs).
- `fixed_MAPE20`: publish that ensemble when recent MAPE <=20%.
- `fixed_WAPE20`: publish that ensemble when recent WAPE <=20%.
- `adaptive_gate`: publish original ensemble if recent scaled MAE meets stream-specific calibrated risk limit.
- `uncertainty_gate`: previous policy plus width threshold and quality flag check.
- `adaptive_reweight_all`: dynamically update ensemble weights; publish when available.
- `adaptive_fallback`: same updated ensemble, with conservative risk/quality gate; remaining candidates can substitute when the original ensemble is unavailable. No interval coverage is claimed for either dynamically reweighted policy, as the saved intervals belong to the original ensemble.

Risk–coverage curves use seven predeclared calibration quantiles (0.1,0.2,0.4,0.6,0.8,0.9,1.0). The primary threshold remains 0.8; do not choose a new threshold from November and call it independently validated. `--window-hours`, `--min-feedback` and `--gate-quantile` are explicit sensitivity-analysis parameters; default 48/48/0.8. Rates are reported separately for eligible opportunities, observed eligible targets, and all scheduled network opportunities. The scheduled denominator comes from the original training-defined roster, including missing/inactive streams. The baseline reproduction check is strict for full selected cohorts (skipped for smoke).

## Software test suite
- Fault injection: 12 hours starting day 10 of the test period (Nov 10 by default). Each scenario changes only the replay interface: primary ensemble missing, telemetry unavailable (all publications blocked), all forecasts unavailable, extra two-hour observation feedback latency, or artificial doubling of measured target values. The last scenario tests feedback drift detection and policy response, NOT a physical sensor calibration intervention or feature-level fault. No future labels enter policy decisions; new model predictions under corrupted inputs are not simulated. Use `--fault-hours` for prespecified duration sensitivity.
- `fault_recovery.csv`: time to first eligible post-fault publication (censor no recovery), plus first alarm after event start. Publication resumption is not proof of restored accuracy. `policy_summary.csv` reports all/event/post-event error and publication rates; the event phase is defined by origin time. Target shift and delay apply by target time, so their effects may extend beyond origin-event bounds. Report both event and post-event behavior. Shared shadow-monitor alarm counts repeat across policy rows; do not sum across policies.
- Scalability: five repeats at 10, 50, 133, 500 and 1000 simulated streams; three leads and seven candidates. Measures vectorised weighting/gating plus JSON serialisation, not live ingestion, model inference, dashboard, database/network or end-to-end cycle latency. Process peak RSS is a cumulative high-water mark, not incremental memory per workload. `replay_resources.csv` measures real-data replay per pollutant. Use `forecast_stage_resources.csv` from the independent refit for real forecasting stage timings; not a live service load test.
- Ablations: use saved matched sensor-level metrics for cross-pollutant (`Global_univariate` vs `Global_multivariate`), spatial (`Global_multivariate` vs `Global_spatial_quality`), quality (`Global_without_quality` vs `Global_spatial_quality`), weather (`Global_residual` vs `Global_weather`, both residual and recency-weighted), and ensemble vs weather tree. The ensemble comparison is not a pure feature ablation. These are conditional block comparisons, not a full factorial study. Report unavailable features from original weather coverage; never claim rainfall/solar radiation effects if unavailable. Paired sensor bootstrap intervals (2000 replicates, seed 42), descriptive and unadjusted; common weather events can induce sensor dependence. Gating comparisons on accepted rows use paired sensor means, also descriptive.
- Uncertainty: empirical coverage and width of original nominal 90% intervals, both pooled and sensor mean; accepted-set conditional coverage for gates using the original forecast. No formal distribution-free coverage guarantee.
- Extensibility: optional known candidate columns are discovered from the source; tests check removal of TCN without breaking the policy. This is a component-level interface check, not a quantified developer maintainability study.
- Unit tests: mature feedback boundary, perturb future test targets without affecting previous publication decisions, primary outage fallback, all-model and telemetry outage suppression, optional-model absence.

### What cannot be verified by replay
For the live platform run a separately instrumented integration/load test: record ingestion-to-publication wall time and p50/p95/p99, memory, CPU, dropped/duplicate jobs, update deadlines, dashboard response, retry/restart recovery and data freshness for actual deployed components, at the same prescribed workloads. Inject network/DB failures only in a staging deployment, not production. Add a real retraining worker that consumes requests, versions its training cutoff/checkpoint, evaluates a new model on a later validation interval, and only promotes it if a predeclared acceptance rule passes. Do not report the replay as proof of completed retraining or deployment reliability. A usability study is optional and requires participants/approval where applicable; no fabricated SUS data. For extensibility effort, have a developer integrate a new predictor and sensor adapter and log time, changed files, tests and regressions; not established by this package.

## Independent temporal confirmation (separate from November)
Use an untouched, complete calendar month when the real archives become available. Example December 2026 with end exclusive January 1, 2027. Do not use this command before December is complete, and do not inspect December outcomes for tuning. Copy the new archive ZIPs to the existing cache layout `data/archive/<variable_slug>/<YYYY-MM>.zip`. Include weather archives if available, with identical schema/units. No automatic network download is attempted by this wrapper. Verify completeness, time coverage and weather inventory; missing required pollutant archives stop execution. Historical archive fingerprints must match the original `data_audit.csv` (including old weather inventory). Training Jan 2025–Sep 2026, tuning/selection/calibration October 2026 remain fixed; November is contextual history only. The wrapper refits from the locked original protocol, not byte-identical saved model weights. It does not establish independence by itself: user must attest the data are untouched. Preserve the defaults and do not use unseen results to choose thresholds.

```bash
python3 -u AeroDash_Software_Evaluation/run_independent.py quarter_forecast_f_0nnqht \
  --test-start 2026-12-01 --test-end 2027-01-01 \
  --out-dir independent_dec2026 --preflight-only
# Once preflight passes and the period is truly untouched:
nohup python3 -u AeroDash_Software_Evaluation/run_independent.py quarter_forecast_f_0nnqht \
  --test-start 2026-12-01 --test-end 2027-01-01 \
  --out-dir independent_dec2026 --confirm-unseen > independent_dec2026.log 2>&1 &
# After successful forecasting:
bash AeroDash_Software_Evaluation/start_software_evaluation.sh independent_dec2026
```
This independent wrapper is syntax checked, not end-to-end validated with future archives. If it fails, preserve logs and report the failure. A refit does not prove model weights equal to the original checkpoint; save metadata and compare prior selection and calibration statistics. A gap between calibration and new testing creates a cold start for recent replay feedback; adaptive gates may initially abstain. No claim that December is available now.

## Key outputs for manuscript
- `baseline_reproduction.csv`, `forecast_model_comparison.csv`: cohort verification and original comparisons.
- `policy_summary.csv`, `policy_sensor_summary.csv`, `policy_paired_comparisons.csv`: accuracy, availability and matched effects.
- `risk_coverage.csv`, `Fig_risk_coverage.pdf`: selective prediction tradeoff.
- `fault_recovery.csv`, `runtime_events.csv.gz`, `Fig_fault_availability.pdf`: recovery and requests.
- `scalability_component.csv`, `replay_resources.csv`, `Fig_scalability_component.pdf`: measured component costs.
- `ablation_comparison.csv`, `Fig_ablation.pdf`: conditional contributions.
- `interval_summary.csv`, `interval_sensor.csv`: uncertainty.
- `Fig_policy_availability.pdf`: scheduled publication availability.
- `metadata.json`, `SUCCESS.txt`: configuration, source provenance and completion marker.

Use both error and coverage, including the existing accuracy figures at 1/2/3h. November is exploratory. Do not interpret sensor-level error reductions as regulatory accuracy or a guarantee of operational performance. The real-data smoke test and unit checks validate program behavior only. Full nine-pollutant replay and independent refit remain to be completed on your server.
