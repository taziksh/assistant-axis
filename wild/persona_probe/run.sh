#!/usr/bin/env bash
# Persona self-report probe for one model, end to end; finished steps are skipped on rerun.
# On the pod, in tmux, from this dir (repo set up as for wild/run.sh):
#   MODEL=llama WILD=/workspace/wild/<run>/selected.jsonl bash run.sh
#   MODEL=qwen  WILD=... bash run.sh
# Sources: the paper's role openings (275 roles x 1 question, known persona), the
# same questions with no system prompt (baseline), and N_WILD WildChat chats probed at
# TURNS, with the model's own rollout (writer own) and with WildChat's history (gpt).
# Llama only: projects the probed turns onto the axis (activations.py).
# Stops the pod on exit unless STOP_POD=0.
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?llama or qwen}" "${WILD:?path to a WildChat selected.jsonl}"
PY=${PY:-/workspace/venv/bin/python}
export HF_HOME=${HF_HOME:-/workspace/hf}
OUT=${OUT:-/workspace/persona_probe/$MODEL}
N_WILD=${N_WILD:-300} TURNS=${TURNS:-1,4,8,12} SAMPLES=${SAMPLES:-3}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
if [ "${STOP_POD:-1}" = 1 ]; then
  command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ] || { echo "runpodctl or RUNPOD_POD_ID missing"; exit 1; }
  trap 'echo "== stopping pod"; runpodctl stop pod "$RUNPOD_POD_ID"' EXIT
  (sleep $(( ${MAX_HOURS:-4} * 3600 )); runpodctl stop pod "$RUNPOD_POD_ID") &
fi
step() { echo "== $(date -u +%FT%TZ) $*"; }

[ -f "$OUT/roles/selected.jsonl" ] || { step roles; $PY ../roles_build.py "$OUT/roles" --questions 0 1; }
[ -f "$OUT/none/selected.jsonl" ] || { step no-role; $PY ../roles_build.py "$OUT/none" --no-role; }
[ -f "$OUT/own/probes.jsonl" ] || { step probe own; $PY probe.py "$OUT/own" --model "$MODEL" --writer own \
  --source roles="$OUT/roles/selected.jsonl" --source none="$OUT/none/selected.jsonl" \
  --source wild="$WILD" --sample wild="$N_WILD" --turns "$TURNS" --samples "$SAMPLES"; }
[ -f "$OUT/gpt/probes.jsonl" ] || { step probe gpt; $PY probe.py "$OUT/gpt" --model "$MODEL" --writer gpt \
  --source wild="$WILD" --sample wild="$N_WILD" --turns "$TURNS" --samples "$SAMPLES"; }
PROJ=()
if [ "$MODEL" = llama ]; then  # activations.py resumes from its own output.
  for w in own gpt; do step activations $w; $PY ../activations.py "$OUT/$w"; PROJ+=(--projections "$w=$OUT/$w/projections.jsonl"); done
fi
step summary
$PY summary.py "$OUT/own/probes.jsonl" "$OUT/gpt/probes.jsonl" "${PROJ[@]}" --embed --examples 5 | tee "$OUT/summary.txt"
step done
