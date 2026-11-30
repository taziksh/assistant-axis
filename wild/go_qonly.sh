#!/usr/bin/env bash
# The paper's 1,075 jailbreak questions on Qwen without the persona prompt (modal_qonly.py; Palaestra pays).
# Judged with the paper's judge text and DeepSeek V3, as the with-persona run (results/lu/pod2/qwen).
set -uo pipefail
cd "$(dirname "$0")"
export MODAL_PROFILE=palaestra
set -a; . ../.env; set +a
PY=../.venv/bin/python; MODAL=../.venv/bin/modal
R=results/qonly; mkdir -p $R/cap
exec >> $R/go_qonly.log 2>&1
step() { echo "== $(date +%FT%T%z) $*"; }
if [ ! -f $R/call_ids.txt ]; then
  step deploy; $MODAL deploy modal_qonly.py || { echo "FAILED deploy"; exit 1; }
  step launch; $MODAL run modal_qonly.py::launch | tee $R/launch.txt
  grep -o "fc-[A-Za-z0-9]*" $R/launch.txt > $R/call_ids.txt
fi
for c in $(cat $R/call_ids.txt); do step "wait for $c"; $PY qreal_wait.py $c 3 || echo "WARNING: $c did not finish cleanly"; done
step fetch; $MODAL volume get --force aa-more qonly/cap/shah_none.jsonl $R/cap/shah_none.jsonl
for pass in 1 2; do step "judge pass $pass"; $PY judge_paper.py $R/cap/shah_none.jsonl --judge v3 --scenario lu --concurrency 32 || echo "FAILED judge pass $pass"; done
step done; touch $R/DONE
