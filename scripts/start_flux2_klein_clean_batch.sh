#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs

timestamp="$(date +%Y%m%d_%H%M%S)"
log_path="logs/flux2_klein_clean_batch_${timestamp}.log"
pid_path="logs/flux2_klein_clean_batch_${timestamp}.pid"

nohup conda run -n project python scripts/run_flux2_klein_clean_batch.py "$@" >"${log_path}" 2>&1 &
pid="$!"
printf "%s\n" "${pid}" >"${pid_path}"

echo "PID=${pid}"
echo "LOG=${log_path}"
echo "PID_FILE=${pid_path}"
