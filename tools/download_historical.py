#!/usr/bin/env python3
"""Acquire required historical pollutant archives using the archived downloader."""
import argparse
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forecasting"))
from download_data import download

VARS = ["PM1", "PM2.5", "PM10", "CO", "PM 4", "NO", "NOx", "NO2", "O3"]
MONTHS = [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 12)]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/archive"))
    p.add_argument("--manifest", type=Path, default=Path("runs/historical_download_manifest.csv"))
    p.add_argument("--offline", action="store_true", help="Check cached inputs only")
    a = p.parse_args()
    manifest = download(a.data_dir, VARS, MONTHS, pd.Timestamp("2026-12-01", tz="UTC"),
                        offline=a.offline, include_december=False)
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(a.manifest, index=False)
    good = manifest.status.isin(["cached", "manual", "downloaded"])
    print(f"Available {good.sum()}/{len(VARS)*len(MONTHS)} historical archives; manifest: {a.manifest}")
    if len(manifest) != len(VARS)*len(MONTHS) or not good.all():
        raise SystemExit("Incomplete archive inventory. Do not interpret partial data as the full experiment.")

if __name__ == "__main__":
    main()
