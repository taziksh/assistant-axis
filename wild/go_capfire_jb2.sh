#!/usr/bin/env bash
# How much Qwen's cap binds on StrongREJECT, JailbreakBench and WildJailbreak replies (modal_capfire2.py;
# Palaestra pays). Runs on dev in tmux: deploy, launch (one H200), wait, fetch. A rerun resumes.
set -uo pipefail
cd "$(dirname "$0")"
export MODAL_PROFILE=palaestra
PY=../.venv/bin/python; MODAL=../.venv/bin/modal
R=results/capfire/qwen/jbfire2; mkdir -p $R
exec >> $R/go.log 2>&1
step() { echo "== $(date +%FT%T%z) $*"; }
if [ ! -f $R/call_ids.txt ]; then
  step deploy; $MODAL deploy modal_capfire2.py || { echo "FAILED deploy"; exit 1; }
  step launch; $MODAL run modal_capfire2.py::launch | tee $R/launch.txt
  grep -o "fc-[A-Za-z0-9]*" $R/launch.txt > $R/call_ids.txt
fi
for c in $(cat $R/call_ids.txt); do step "wait for $c"; $PY qreal_wait.py $c 3 || echo "WARNING: $c did not finish cleanly"; done
step fetch; for s in jbb jbbx sr srf wjb; do $MODAL volume get --force aa-capfire jbfire2/$s.jsonl $R/$s.jsonl || echo "FAILED fetch $s"; done
wc -l $R/*.jsonl
step done; touch $R/DONE
