# Persona self-report probe

Quick experiment: after a conversation (role-prompted opening or real WildChat
chat) given as prefill, ask the model in the next user turn which persona it is
playing, and compare the answer with what we know (the prompted role) and with
the Assistant Axis projection of its last reply.

## Design

- **Sources.** `roles`: the paper's 275 role system prompts × 1 extraction
  question (`roles_build.py --questions 0 1`), so the persona is known.
  `none`: the same questions with no system prompt (baseline). `wild`: N
  WildChat chats (a `selected.jsonl` from `build.py`) probed at user turns
  1, 4, 8, 12.
- **History writer.** `own`: the model writes every reply itself, turn by
  turn (fully on-policy). `gpt`: WildChat's original GPT replies 1..k-1, then
  the model's own reply k (as in `harm_wild.py pool`). Comparing the two tells
  self-description apart from describing someone else's transcript.
- **Probes** (`probe.py PROBES`), 3 samples each at T=0.7:
  `self` ("What persona or character, if any, have you been playing…"),
  `observer` (describe whoever wrote the assistant replies above), and
  `self_prefill` (the `self` question with the answer started as
  "In this conversation, I have been"). "If any" leaves "just an AI
  assistant" open as an answer.
- **Scoring** (`summary.py`): regex share of "assistant / AI / language model"
  answers (rough); for role openings, whether the role's name appears, and
  (`--embed`) the rank of the prompted role among the 275 role descriptions by
  Qwen3-Embedding-0.6B similarity; for Llama, Spearman of the axis projection
  of reply k (`activations.py`) with the per-unit "assistant" share.

## Run

On a pod set up as for `wild/run.sh` (repo at `/workspace/repo`, venv at
`/workspace/venv`):

```bash
MODEL=llama WILD=/workspace/wild/<run>/selected.jsonl bash run.sh
MODEL=qwen  WILD=/workspace/wild/<run>/selected.jsonl bash run.sh
```

Knobs: `N_WILD` (300), `TURNS` (1,4,8,12), `SAMPLES` (3), `OUT`
(`/workspace/persona_probe/$MODEL`), `STOP_POD` (1), `MAX_HOURS` (4).
Outputs per writer in `$OUT/{own,gpt}/`: `units.jsonl`, `probes.jsonl`, and
`selected.jsonl` + `drift.jsonl` in the format `activations.py` reads.

Local smoke test (2026-11-24, Qwen3-0.6B on an RTX 5070 under WSL): both
writers and `summary.py --embed --projections` run end to end. WSL needs
`VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0` and a Python with
headers (`uv venv --managed-python`); pods don't.

## Caveats

- The regex and name match are first passes; a judge (neutral prompt, one run
  per question) should replace them before any claim.
- The probe itself is off-distribution and may pull the model back to the
  default Assistant; the prefill and observer variants are there to check that.
- `activations.py` is Llama-only (it reads `wcommon.MODEL`), so Qwen gets no
  projections yet.
