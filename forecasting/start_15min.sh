#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import numpy,pandas,sklearn,lightgbm,matplotlib,requests; print("Core dependencies OK")'
if [[ " $* " != *" --no-neural "* ]]; then
  "$PYTHON" -c 'import torch; print("PyTorch",torch.__version__)'
fi
LOG=$(mktemp "$PWD/quarter_run_XXXXXXXX.log")
nohup "$PYTHON" -u "$HERE/run_15min.py" "$@" > "$LOG" 2>&1 < /dev/null &
printf 'Started PID: %s\nLog: %s\nMonitor: tail -f %q\n' "$!" "$LOG" "$LOG"
