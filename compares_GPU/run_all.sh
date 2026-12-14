#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_PYTHON="$TASK_DIR/../conda/envs/act_func/bin/python"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="$TASK_DIR/.mpl"
"$TASK_PYTHON" -u "$TASK_DIR/benchmark.py" --model sine --device cuda:0 >> "$TASK_DIR/sine.log" 2>&1 &
SINE_PID=$!
"$TASK_PYTHON" -u "$TASK_DIR/benchmark.py" --model ripple --device cuda:1 >> "$TASK_DIR/ripple.log" 2>&1 &
RIPPLE_PID=$!
trap 'kill "$SINE_PID" "$RIPPLE_PID" 2>/dev/null || true' INT TERM
RESULT=0
wait "$SINE_PID" || RESULT=1
wait "$RIPPLE_PID" || RESULT=1
if [[ "$RESULT" != 0 ]]; then
    echo 'A GPU worker failed; inspect sine.log and ripple.log.' >&2
    exit "$RESULT"
fi
"$TASK_PYTHON" -u "$TASK_DIR/sensitivity.py" --model sine --device cuda:0 >> "$TASK_DIR/sensitivity_sine.log" 2>&1 &
SINE_PID=$!
"$TASK_PYTHON" -u "$TASK_DIR/sensitivity.py" --model ripple --device cuda:1 >> "$TASK_DIR/sensitivity_ripple.log" 2>&1 &
RIPPLE_PID=$!
wait "$SINE_PID" || RESULT=1
wait "$RIPPLE_PID" || RESULT=1
if [[ "$RESULT" != 0 ]]; then exit "$RESULT"; fi
"$TASK_PYTHON" "$TASK_DIR/verify_results.py" > "$TASK_DIR/verification.log" 2>&1
"$TASK_PYTHON" "$TASK_DIR/report.py" > "$TASK_DIR/report.log" 2>&1
