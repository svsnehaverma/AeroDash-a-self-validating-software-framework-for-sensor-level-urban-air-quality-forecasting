#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
if [[ $# -lt 1 ]]; then echo "Usage: bash $0 quarter_forecast_RESULT_DIR_OR_ZIP [options]" >&2; exit 2; fi
[[ -e "$1" ]] || { echo "Missing source: $1" >&2; exit 2; }
"$PYTHON" -c 'import numpy,pandas,matplotlib,sqlite3'
log=$(mktemp "${PWD}/research_final_run_XXXXXXXX.log")
# Tiny per-stream regressions are faster with one BLAS thread.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup "$PYTHON" -u "$HERE/run_final_validation.py" "$@" > "$log" 2>&1 </dev/null &
printf 'Started PID: %s\nLog: %s\nMonitor: tail -f %s\n' "$!" "$log" "$log"
