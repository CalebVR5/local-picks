#!/bin/zsh
# Asks the 7B again about tracks whose cached answer was invalid, in chunks of
# CHUNK track ids from FILE, with the same memory check and pauses as
# scripts/batch_enrich.sh. Extra arguments go to enrich, e.g. a new seed:
#   scripts/retry_invalid.sh FILE CHUNK --seed 7 --temperature 0.3
set -u
cd "${0:A:h}/.."
ids=("${(@f)$(<$1)}") chunk=${2:-20} model=qwen2.5:7b
shift 2 2>/dev/null; extra=("$@")
log=exports/batch_enrich.log
caffeinate -is -w $$ &
tight() {
  local free swap
  free=$(memory_pressure | awk '/free percentage/ {gsub("%",""); print $NF}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
  (( free < 10 )) && (( low += 1 )) || low=0
  (( low >= 3 || swap > 8500 )) && { print "free ${free}% swap ${swap}M"; return 0 }
  return 1
}
for (( i = 1; i <= ${#ids}; i += chunk )); do
  part=(${ids[i,i+chunk-1]})
  print "=== $(date '+%F %T') retry ${#part} tracks from $i" | tee -a $log
  uv run localpicks enrich --model $model --retry-invalid $extra ${part/#/--track-id=} >> $log 2>&1 &
  job=$! low=0
  while kill -0 $job 2>/dev/null; do
    tight > exports/.memory_check && why=$(<exports/.memory_check) && {
      print "=== $(date '+%F %T') memory tight ($why): stopping" | tee -a $log
      kill $job; pkill -f "localpicks enrich --model"; ollama stop $model; exit 1
    }
    sleep 30
  done
  ollama stop $model
  (( i + chunk <= ${#ids} )) && sleep 180
done
print "=== $(date '+%F %T') retry finished" | tee -a $log
