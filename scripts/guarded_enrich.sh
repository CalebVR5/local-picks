#!/bin/zsh
# Runs one `localpicks enrich` command with the memory check from
# scripts/batch_enrich.sh: it stops the run and unloads the model if free
# memory stays under 10% for 90 s or swap passes 8.5 GB. Cached answers are
# kept, so rerunning the same command resumes.
#   scripts/guarded_enrich.sh --model qwen2.5:3b --limit 200
set -u
cd "${0:A:h}/.."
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
print "=== $(date '+%F %T') enrich $*" | tee -a $log
uv run localpicks enrich "$@" >> $log 2>&1 &
job=$! low=0
while kill -0 $job 2>/dev/null; do
  tight > exports/.memory_check && why=$(<exports/.memory_check) && {
    print "=== $(date '+%F %T') memory tight ($why): stopping" | tee -a $log
    kill $job; pkill -f "localpicks enrich --model"; ollama stop qwen2.5:3b; ollama stop qwen2.5:7b
    exit 1
  }
  sleep 30
done
ollama stop qwen2.5:3b; ollama stop qwen2.5:7b
print "=== $(date '+%F %T') enrich $* finished" | tee -a $log
