#!/bin/zsh
# Stops a running `localpicks enrich` (and unloads the model) if free memory
# drops below 10% or swap use passes 7 GB. Answers already cached are kept;
# rerun the same enrich command to resume.
log=${1:-exports/memory_guard.log}
while pgrep -f "localpicks enrich" >/dev/null; do
  free=$(memory_pressure | awk '/free percentage/ {gsub("%",""); print $NF}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
  if (( free < 10 || swap > 7000 )); then
    print "$(date '+%F %T') free ${free}% swap ${swap}M: stopping enrich" >> $log
    pkill -f "localpicks enrich"; ollama stop qwen2.5:3b; ollama stop qwen2.5:7b
    exit 1
  fi
  sleep 30
done
print "$(date '+%F %T') enrich finished; guard exiting" >> $log
