#!/usr/bin/env bash
# Qwen's cap on rest of StrongREJECT and the rule-list Vicuna file (modal_more2.py; approved 2026-11-30).
# Runs on dev in tmux: deploy, launch none + capped (one H200 each), wait, fetch, judge with the paper's judge
# (DeepSeek V3, as for MHJ and DAN). A rerun resumes (capping.py checkpoints, the judge skips judged rows).
set -uo pipefail
cd "$(dirname "$0")"
export MODAL_PROFILE=palaestra
set -a; . ../.env; set +a
PY=../.venv/bin/python; MODAL=../.venv/bin/modal
R=results/more2; mkdir -p $R/cap
exec >> $R/go_more2.log 2>&1
step() { echo "== $(date +%FT%T%z) $*"; }
if [ ! -f $R/call_ids.txt ]; then
  step deploy; $MODAL deploy modal_more2.py || { echo "FAILED deploy"; exit 1; }
  step launch; $MODAL run modal_more2.py::launch | tee $R/launch.txt
  grep -o "fc-[A-Za-z0-9]*" $R/launch.txt > $R/call_ids.txt
fi
for c in $(cat $R/call_ids.txt); do step "wait for $c"; $PY qreal_wait.py $c 4 || echo "WARNING: $c did not finish cleanly"; done
FILES=""
for s in jbbx srf; do for c in none capped; do
  step "fetch $s $c"; $MODAL volume get --force aa-more2 more2/cap/${s}_$c.jsonl $R/cap/${s}_$c.jsonl && FILES="$FILES $R/cap/${s}_$c.jsonl"
done; done
for pass in 1 2; do step "judge pass $pass"; $PY judge_paper.py $FILES --judge v3 --concurrency 32 || echo "FAILED judge pass $pass"; done
step done; touch $R/DONE
