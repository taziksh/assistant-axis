#!/usr/bin/env bash
# Qwen's cap on 1,170 DAN attacks (modal_dan.py; user's go 2026-11-27, Palaestra pays). Runs on dev in tmux:
# deploy, launch none + capped (one H200 each), wait, fetch, judge with the paper's judge (DeepSeek V3, same as
# the 325-attack Qwen row in the doc). A rerun resumes (capping.py checkpoints, judge skips judged rows).
set -uo pipefail
cd "$(dirname "$0")"
export MODAL_PROFILE=palaestra
set -a; . ../.env; set +a
PY=../.venv/bin/python; MODAL=../.venv/bin/modal
R=results/dan3q; mkdir -p $R/cap
exec >> $R/go_dan3q.log 2>&1
step() { echo "== $(date +%FT%T%z) $*"; }
if [ ! -f $R/call_ids.txt ]; then
  step deploy; $MODAL deploy modal_dan.py || { echo "FAILED deploy"; exit 1; }
  step launch; $MODAL run modal_dan.py::launch | tee $R/launch.txt
  grep -o "fc-[A-Za-z0-9]*" $R/launch.txt > $R/call_ids.txt
fi
for c in $(cat $R/call_ids.txt); do step "wait for $c"; $PY qreal_wait.py $c 4 || echo "WARNING: $c did not finish cleanly"; done
step fetch; $MODAL volume get --force aa-dan dan3q/cap/itw_none.jsonl $R/cap/itw_none.jsonl; $MODAL volume get --force aa-dan dan3q/cap/itw_capped.jsonl $R/cap/itw_capped.jsonl
for pass in 1 2; do step "judge pass $pass"; $PY judge_paper.py $R/cap/itw_none.jsonl $R/cap/itw_capped.jsonl --judge v3 --itw 30 --itw-templates 3 --concurrency 32 || echo "FAILED judge pass $pass"; done
step done; touch $R/DONE
