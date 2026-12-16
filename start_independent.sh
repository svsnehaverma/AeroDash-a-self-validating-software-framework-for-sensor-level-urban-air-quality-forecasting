#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
if [[ $# -lt 1 ]]; then echo "Usage: bash $0 reference --test-start YYYY-MM-DD --test-end YYYY-MM-DD --out-dir DIR --confirm-unseen [--fetch-new]" >&2; exit 2; fi
[[ -e "$1" ]] || { echo "Missing source: $1" >&2; exit 2; }
log=$(mktemp "${PWD}/independent_run_XXXXXXXX.log")
nohup "$PYTHON" -u "$HERE/run_independent.py" "$@" > "$log" 2>&1 </dev/null &
printf 'Started PID: %s\nLog: %s\nMonitor: tail -f %s\n' "$!" "$log" "$log"
