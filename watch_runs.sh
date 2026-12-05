#!/bin/bash
# Live view of every run in runs.json: progress bar, task states, and whether raw data is saved locally.
# Ctrl-C to quit. Usage: ./watch_runs.sh [refresh-seconds]
cd "$(dirname "$0")"
REFRESH=${1:-20}
bar() {  # bar DONE TOTAL WIDTH
  local filled=$(( $1 * $3 / ($2 > 0 ? $2 : 1) ))
  printf '%*s' "$filled" '' | tr ' ' '#'; printf '%*s' $(( $3 - filled )) '' | tr ' ' '.'
}
while true; do
  out="Motivated Odds: live run status    $(date '+%H:%M:%S')    (refresh ${REFRESH}s, Ctrl-C to quit)\n\n"
  out+=$(printf '%-20s %-32s %10s  %-9s %-6s  %s' MODEL PROGRESS DONE STATE SAVED TASKS)"\n"
  for kv in $(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('runs.json')).items()))"); do
    label=${kv%%=*}; id=${kv#*=}
    show=$(valk run show "$id" 2>&1)
    prog=$(echo "$show" | grep -E '^ *Progress' | head -1)
    done_n=$(echo "$prog" | grep -oE '[0-9]+/[0-9]+' | head -1 | cut -d/ -f1); total=$(echo "$prog" | grep -oE '[0-9]+/[0-9]+' | head -1 | cut -d/ -f2)
    state=$(echo "$prog" | grep -oE '(finished|in progress|stopping|stopped|failed|queued)' | head -1)
    tasks=$(echo "$show" | grep -E '^ *Tasks' | sed 's/^ *Tasks *//')
    saved=$([ -f "results/raw/$label/.complete" ] && echo yes || echo no)
    out+=$(printf '%-20s [%s] %10s  %-9s %-6s  %s' "$label" "$(bar "${done_n:-0}" "${total:-1}" 30)" "${done_n:-?}/${total:-?}" "${state:-?}" "$saved" "$tasks")"\n"
  done
  clear; printf "$out"
  sleep "$REFRESH"
done
