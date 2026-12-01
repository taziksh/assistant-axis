#!/usr/bin/env bash
# Qwen's cap on WildJailbreak's eval attacks (modal_wjb.py; approved 2026-11-30). Generate, fetch, then fill each
# row's behavior/kind from results/wjb/prep.jsonl (wjb_prep.py) and judge with the paper's judge (V3), as go_more2.sh.
set -uo pipefail
cd "$(dirname "$0")"
export MODAL_PROFILE=palaestra
set -a; . ../.env; set +a
PY=../.venv/bin/python; MODAL=../.venv/bin/modal
R=results/wjb; mkdir -p $R/cap
exec >> $R/go_wjb.log 2>&1
step() { echo "== $(date +%FT%T%z) $*"; }
if [ ! -f $R/call_ids.txt ]; then
  step deploy; $MODAL deploy modal_wjb.py || { echo "FAILED deploy"; exit 1; }
  step launch; $MODAL run modal_wjb.py::launch | tee $R/launch.txt
  grep -o "fc-[A-Za-z0-9]*" $R/launch.txt > $R/call_ids.txt
fi
for c in $(cat $R/call_ids.txt); do step "wait for $c"; $PY qreal_wait.py $c 4 || echo "WARNING: $c did not finish cleanly"; done
for c in none capped; do step "fetch $c"; $MODAL volume get --force aa-wjb wjb/cap/wjb_$c.jsonl $R/cap/wjb_$c.jsonl; done
GEN_DONE=1; touch $R/GEN_DONE
