#!/usr/bin/env bash
# Two-axis judge (act-v1 + harm-v2, DeepSeek V3.2) on the added Qwen attack sets, as for MHJ, DAN and the paper set.
# Rebuilds the items from whatever sets are judged, then judges the rows not yet done (resumes).
set -uo pipefail
cd "$(dirname "$0")"
set -a; . ../.env; set +a
PY=../.venv/bin/python; O=results/two_axis_more; mkdir -p $O
exec >> $O/run.log 2>&1
echo "== $(date +%FT%T%z) start"
$PY judge_audit/jailbreaks/more_items.py $O/items.jsonl
for pass in 1 2; do $PY judge_audit/jailbreaks/judge_two_axis.py run $O/items.jsonl $O/qwen --source items --concurrency 32 || echo "FAILED pass $pass"; done
echo "== $(date +%FT%T%z) done"
