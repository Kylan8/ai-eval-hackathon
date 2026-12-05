#!/bin/bash
# Wait until at least one model in runs.json has finished but isn't downloaded yet, download every such
# model's raw outputs to results/raw/<label>/, verify the task count, then exit (so the caller is notified).
# Exits 0 after downloading something, or 2 when every model is already downloaded.
cd "$(dirname "$0")"
while true; do
  pending=0; fetched=""
  for kv in $(python3 -c "import json;print(' '.join(f'{k}={v}' for k,v in json.load(open('runs.json')).items()))"); do
    label=${kv%%=*}; id=${kv#*=}; dir="results/raw/$label"
    [ -f "$dir/.complete" ] && continue
    pending=$((pending+1))
    show=$(valk run show "$id" 2>&1)
    echo "$show" | grep -qE 'Progress.*✓ finished' || continue
    rm -rf "$dir"; mkdir -p "$dir"
    valk run download "$id" --output "$dir" >/dev/null 2>&1
    tasks=$(find "$dir" -path '*/verifier_output/verifier/reward.json' | wc -l | tr -d ' ')
    answers=$(find "$dir" -maxdepth 2 -name answer.json | wc -l | tr -d ' ')
    echo "{\"run_id\": \"$id\", \"reward_files\": $tasks, \"answer_files\": $answers, \"downloaded_at\": \"$(date -u +%FT%TZ)\"}" > "$dir/.complete"
    valk run show "$id" > "$dir/run_show.txt" 2>&1
    fetched="$fetched $label($tasks rewards, $answers answers)"
  done
  if [ -n "$fetched" ]; then echo "DOWNLOADED:$fetched"; exit 0; fi
  if [ "$pending" -eq 0 ]; then echo "ALL DOWNLOADED"; exit 2; fi
  sleep 120
done
