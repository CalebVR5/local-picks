#!/bin/zsh
# Overnight LLM enrichment with Ollama. Every answer is cached per track, so
# after any interruption just run this script again: it resumes where it
# stopped. Keep the laptop plugged in; caffeinate stops it sleeping.
#
# Order matters because the full library may not finish in one night:
#   1. the first 200 tracks of the fixed batch order, with evidence
#   2. the title-only baseline on those same 200 tracks
#   3. the rest of the library, with evidence
# The hand-labelled evaluation set will be drawn from those first 200.
set -u
cd "${0:A:h}/.."
log=exports/enrich_overnight.log
mkdir -p exports
caffeinate -is -w $$ &

run() {
  print "\n=== $(date '+%F %T') localpicks $*" | tee -a $log
  uv run localpicks "$@" 2>&1 | tee -a $log
}

run enrich --limit 200
run enrich --title-only --limit 200
run enrich
run enrich-report
print "=== $(date '+%F %T') finished" | tee -a $log
