# Saved result summaries

These are selected derived tables and run metadata from the three completed historical runs. The SHA-256 of each original archive and original/included file is recorded in `provenance.json`. Absolute private server paths were replaced by portable relative paths where present; no other transformations were applied. The top-level entry-script hashes for all three experiments match their archived metadata exactly. Complete forecast predictions, raw measurements, high-volume sensor-level records, and model checkpoints remain outside Git. Confirm rights to redistribute even these derived tables before any public release.

- `quarter_forecast_f_0nnqht`: model, lead, calibration inputs, data audit, weather and summary performance with 1/2/3 h results.
- `software_eval_6ks36e8j`: policy, ablation, comparative error, interval coverage, and component timing.
- `research_final_gbzjbhs8`: equal-coverage comparison, adaptive intervals, faults, runtime refits, and local timing.

The original large result archive is needed to rerun the offline validation, and can be requested from the authors or regenerated using the archived pipeline. These are not independent December results. No claims about a later unseen test or full cloud deployment are supported by these artifacts.
