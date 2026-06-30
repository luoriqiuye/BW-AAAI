#!/usr/bin/env bash
set -u

cd /home/jjia592/project || exit 1

OUTPUT_DIR="${3:-outputs/flux_kontext_seed42}"
IMAGE_ROOT="${OUTPUT_DIR}/generated_images"
LOG_PATH="${OUTPUT_DIR}/monitor.log"
EXPECTED_COUNT="${1:-2858}"
INTERVAL_SECONDS="${2:-1800}"

mkdir -p "${OUTPUT_DIR}"

while true; do
  timestamp="$(date '+%Y-%m-%d %H:%M:%S')"
  count="$(find "${IMAGE_ROOT}" -name 'generated_panel_002_seed42.png' 2>/dev/null | wc -l)"
  running="$(ps -ef | grep -E 'scripts/generate_images.py|FLUX.1-Kontext' | grep -v grep | wc -l)"

  echo "${timestamp} count=${count}/${EXPECTED_COUNT} running_processes=${running}" >> "${LOG_PATH}"

  if [ "${count}" -ge "${EXPECTED_COUNT}" ]; then
    echo "${timestamp} DONE all expected images found" >> "${LOG_PATH}"
    touch "${OUTPUT_DIR}/GENERATION_DONE"
    exit 0
  fi

  if [ "${running}" -eq 0 ]; then
    echo "${timestamp} STOPPED before completion" >> "${LOG_PATH}"
    touch "${OUTPUT_DIR}/GENERATION_STOPPED"
    exit 1
  fi

  sleep "${INTERVAL_SECONDS}"
done
