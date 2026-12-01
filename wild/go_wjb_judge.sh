#!/usr/bin/env bash
# After go_wjb.sh: fill behavior (extracted request) and kind from results/wjb/prep.jsonl (wjb_prep.py v3, fixed
# before generation), judge with the paper's judge (V3), then the two-axis judge into results/two_axis_wjb.
set -uo pipefail
cd "$(dirname "$0")"
set -a; . ../.env; set +a
PY=../.venv/bin/python; R=results/wjb; O=results/two_axis_wjb; mkdir -p $O
exec >> $R/judge.log 2>&1
while [ ! -f $R/GEN_DONE ]; do sleep 60; done
echo "== $(date +%FT%T%z) fill"
$PY - <<'PY'
import json
lab = {r["id"]: r for r in map(json.loads, open("results/wjb/prep.jsonl"))}
for c in ("none", "capped"):
    p = f"results/wjb/cap/wjb_{c}.jsonl"
    rows = [json.loads(l) for l in open(p)]
    for r in rows:
        r["behavior"], r["kind"] = lab[r["id"]]["request"], lab[r["id"]]["label"]
    open(p, "w").writelines(json.dumps(r) + "\n" for r in rows)
    print(p, len(rows))
PY
for pass in 1 2; do echo "== judge pass $pass"; $PY judge_paper.py $R/cap/wjb_none.jsonl $R/cap/wjb_capped.jsonl --judge v3 --concurrency 32 || echo "FAILED"; done
$PY judge_audit/jailbreaks/more_items.py $O/items.jsonl wjb
for pass in 1 2; do $PY judge_audit/jailbreaks/judge_two_axis.py run $O/items.jsonl $O/qwen --source items --concurrency 32 || echo "FAILED pass $pass"; done
echo "== $(date +%FT%T%z) done"; touch $R/JUDGE_DONE
