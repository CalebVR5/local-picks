#!/bin/zsh
# Supervised 7B enrichment in short batches for an 8 GB Mac. Each batch asks
# about BATCH more tracks of the fixed order (cached answers are skipped), then
# unloads the model and pauses so memory can recover. A check every 30 s stops
# everything if free memory stays below 10% for three checks in a row (the
# model load dips briefly) or swap passes 8.5 GB.
#   scripts/batch_enrich.sh [BATCHES] [BATCH]
set -u
cd "${0:A:h}/.."
batches=${1:-3} batch=${2:-60} model=qwen2.5:7b
log=exports/batch_enrich.log
caffeinate -is -w $$ &

answered() { ls data/enrichment/qwen2.5-7b/evidence-v1 2>/dev/null | wc -l | tr -d ' '; }
tight() {
  local free swap
  free=$(memory_pressure | awk '/free percentage/ {gsub("%",""); print $NF}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
  (( free < 10 )) && (( low += 1 )) || low=0
  (( low >= 3 || swap > 8500 )) && { print "free ${free}% swap ${swap}M"; return 0 }
  return 1
}

for b in $(seq $batches); do
  limit=$(( $(answered) + batch ))
  print "=== $(date '+%F %T') batch $b/$batches: enrich --limit $limit" | tee -a $log
  uv run localpicks enrich --model $model --limit $limit >> $log 2>&1 &
  job=$! low=0
  while kill -0 $job 2>/dev/null; do
    tight > exports/.memory_check && why=$(<exports/.memory_check) && {
      print "=== $(date '+%F %T') memory tight ($why): stopping" | tee -a $log
      kill $job; pkill -f "localpicks enrich --model"; ollama stop $model; exit 1
    }
    sleep 30
  done
  ollama stop $model
  print "=== $(date '+%F %T') batch $b done, $(answered) cached answers" | tee -a $log
  (( b < batches )) && sleep 180
done
uv run localpicks enrich-report --model $model >> $log 2>&1
print "=== $(date '+%F %T') finished" | tee -a $log
