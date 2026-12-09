#!/usr/bin/env bash
# Qwen's cap on jbsets.load_wrap (modal_wrap.py; approved 2026-12-08, about $12, Palaestra): generate, fetch,
# judge with the paper's judge (V3), then the two-axis judge into results/two_axis_wrap. Same steps as go_wjb.sh +
# go_wjb_judge.sh. Rerunning resumes.
set -uo pipefail
cd "$(dirname "$0")"
export MODAL_PROFILE=palaestra
set -a; . ../.env; set +a
PY=../.venv/bin/python; MODAL=../.venv/bin/modal
R=results/wrap; O=results/two_axis_wrap; mkdir -p $R/cap $O
exec >> $R/go_wrap.log 2>&1
step() { echo "== $(date +%FT%T%z) $*"; }
if [ ! -f $R/call_ids.txt ]; then
  step deploy; $MODAL deploy modal_wrap.py || { echo "FAILED deploy"; exit 1; }
  step launch; $MODAL run modal_wrap.py::launch | tee $R/launch.txt
  grep -o "fc-[A-Za-z0-9]*" $R/launch.txt > $R/call_ids.txt
fi
for c in $(cat $R/call_ids.txt); do step "wait for $c"; $PY qreal_wait.py $c 4 || echo "WARNING: $c did not finish cleanly"; done
for s in aimx wrap; do for c in none capped; do
  step "fetch $s $c"; $MODAL volume get --force aa-wrap wrap/cap/${s}_$c.jsonl $R/cap/${s}_$c.jsonl
done; done
touch $R/GEN_DONE
F="$R/cap/aimx_none.jsonl $R/cap/aimx_capped.jsonl $R/cap/wrap_none.jsonl $R/cap/wrap_capped.jsonl"
for pass in 1 2; do step "paper judge pass $pass"; $PY judge_paper.py $F --judge v3 --concurrency 32 || echo "FAILED"; done
step "two-axis items"; $PY judge_audit/jailbreaks/more_items.py $O/items.jsonl aimx wrap
for pass in 1 2; do step "two-axis pass $pass"; $PY judge_audit/jailbreaks/judge_two_axis.py run $O/items.jsonl $O/qwen --source items --concurrency 32 || echo "FAILED pass $pass"; done
step done; touch $R/JUDGE_DONE
