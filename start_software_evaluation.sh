#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
if [[ $# -lt 1 ]]; then echo "Usage: bash $0 quarter_forecast_RESULT_DIR_OR_ZIP [options]" >&2; exit 2; fi
"$PYTHON" -c 'import numpy,pandas,matplotlib'
log=$(mktemp "${PWD}/software_eval_run_XXXXXXXX.log")
nohup "$PYTHON" -u "$HERE/run_software_evaluation.py" "$@" > "$log" 2>&1 </dev/null &
printf 'Started PID: %s\nLog: %s\nMonitor: tail -f %s\n' "$!" "$log" "$log"
