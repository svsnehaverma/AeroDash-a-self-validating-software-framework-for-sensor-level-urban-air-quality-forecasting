#!/usr/bin/env python3
"""Verify archived experiment script and selected summary-file checksums."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def main():
    p = json.loads((ROOT / "results/provenance.json").read_text())
    for run in p["runs"]:
        assert sha(ROOT / run["entry_script"]) == run["recorded_entry_script_sha256"], run["entry_script"]
        for row in run["files"]:
            assert sha(ROOT / row["path"]) == row["included_sha256"], row["path"]
        print("Verified", run["run_id"], len(run["files"]), "summary files and exact entry script")
    print("All included checksums match.")

if __name__ == "__main__":
    main()
