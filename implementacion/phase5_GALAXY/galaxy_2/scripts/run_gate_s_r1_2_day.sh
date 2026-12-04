#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT_ROOT=${GALAXY2_GATE_S_ROOT:-"$PROJECT_ROOT/artifacts/gate_s_discovery_r1_2"}
DEADLINE_LOCAL=${GALAXY2_DAY_DEADLINE_LOCAL:-23:30}
MIN_START_WINDOW_MINUTES=${GALAXY2_MIN_START_WINDOW_MINUTES:-130}
STOP_FILE=${GALAXY2_DAY_STOP_FILE:-"$OUTPUT_ROOT/STOP_AFTER_CURRENT"}

if [[ ! $DEADLINE_LOCAL =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]]; then
  echo "GALAXY2_DAY_DEADLINE_LOCAL must use HH:MM (24-hour local time)" >&2
  exit 64
fi
if [[ ! $MIN_START_WINDOW_MINUTES =~ ^[0-9]+$ ]] || (( MIN_START_WINDOW_MINUTES < 1 )); then
  echo "GALAXY2_MIN_START_WINDOW_MINUTES must be a positive integer" >&2
  exit 64
fi

deadline_epoch=$(date -d "$(date +%F) $DEADLINE_LOCAL" +%s)
now_epoch=$(date +%s)
if (( deadline_epoch <= now_epoch )); then
  echo "Today's deadline ($DEADLINE_LOCAL) has already passed; nothing was started."
  exit 0
fi

mkdir -p "$OUTPUT_ROOT/logs"
export GALAXY2_GATE_S_ROOT="$OUTPUT_ROOT"
export GALAXY2_ACKNOWLEDGE=${GALAXY2_ACKNOWLEDGE:-RETROSPECTIVE_NON_CONFIRMATORY_SEARCH}
export GALAXY2_MAX_WORKERS=${GALAXY2_MAX_WORKERS:-8}
export GALAXY2_SESSION_JOBS=${GALAXY2_SESSION_JOBS:-8}
export GALAXY2_MIN_FREE_VRAM_MIB=${GALAXY2_MIN_FREE_VRAM_MIB:-20000}

count_completed() {
  find "$OUTPUT_ROOT/runs" -name run.json -type f 2>/dev/null | wc -l
}

session_number=0
while true; do
  if [[ -e $STOP_FILE ]]; then
    echo "$(date --iso-8601=seconds) Safe-stop marker detected; no new session started."
    break
  fi

  now_epoch=$(date +%s)
  remaining_seconds=$((deadline_epoch - now_epoch))
  required_seconds=$((MIN_START_WINDOW_MINUTES * 60))
  if (( remaining_seconds < required_seconds )); then
    echo "$(date --iso-8601=seconds) Only $((remaining_seconds / 60)) minutes remain; stopping between sessions."
    break
  fi

  before=$(count_completed)
  session_number=$((session_number + 1))
  echo "$(date --iso-8601=seconds) Starting session $session_number at $before durable lineages."
  "$PROJECT_ROOT/scripts/run_gate_s_r1_2_session.sh"
  after=$(count_completed)
  echo "$(date --iso-8601=seconds) Session $session_number ended at $after durable lineages."

  if (( after <= before )); then
    echo "No additional lineage was committed; the day runner is stopping safely."
    break
  fi
  if (( after >= 288 )); then
    echo "The complete 288-lineage matrix is present; the day runner is finished."
    break
  fi
done

echo "$(date --iso-8601=seconds) Day runner stopped with $(count_completed) durable lineages."
