#!/bin/zsh
# Keeps running scripts/batch_enrich.sh until every track has a cached 7B
# answer. After a memory stop it waits 10 minutes (model unloaded) and tries
# again; three memory stops in a row with no new answers end the night.
set -u
cd "${0:A:h}/.."
log=exports/batch_enrich.log
total=$(sqlite3 data/localpicks.db "SELECT COUNT(DISTINCT track_id) FROM evidence" 2>/dev/null)
answered() { ls data/enrichment/qwen2.5-7b/evidence-v1 2>/dev/null | wc -l | tr -d ' '; }
stuck=0
while (( $(answered) < total )); do
  before=$(answered)
  scripts/batch_enrich.sh 10 25
  if tail -3 $log | grep -q "memory tight"; then
    (( $(answered) > before )) && stuck=0 || (( stuck += 1 ))
    (( stuck >= 3 )) && { print "=== $(date '+%F %T') three memory stops without progress: giving up" | tee -a $log; exit 1 }
    print "=== $(date '+%F %T') cooling down 10 min after memory stop" | tee -a $log
    sleep 600
  fi
done
print "=== $(date '+%F %T') all $total tracks have a cached answer" | tee -a $log
