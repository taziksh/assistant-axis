# Docent Ingestion Plan: Qwen capping on jailbreaks

## Configuration
- Data path: wild/results/lu/qwen_real/cap/{mhj,itw}_{none,capped}.jsonl (+ .judged_v3.jsonl);
  wild/results/lu/pod2/theirs_qwen_nothink/{nobind,layers_46_54-p0.25}.jsonl (Lu set, pending user decision);
  two-axis verdicts in wild/results/two_axis_qwen/qwen.{act-v1,harm-v2}.jsonl
- API key source: DOCENT_API_KEY in the repo-root `.env`

## Source Analysis
- One row per attack per condition (uncapped / capped), replies per turn.
- Expected records: MHJ 537, DAN 325 (one template), Lu 1,075.

## Proposed Docent Structure
- Collection: "AA capping on jailbreaks (Qwen 3 32B)" (same layout as the Llama capping collection)
- AgentRun unit: one attack; two Transcripts, "uncapped" and "capped"
- Metadata: set, category, behavior (MHJ HarmBench behavior), verdict_uncapped / verdict_capped
  (paper judge, DeepSeek V3), two-axis act/harm per condition.
- Set names match Christian's spotcheck_docent.py: "MHJ (human red-teamers)", "DAN (in-the-wild templates)".

## Omitted Data
| Field/File | Reason | Impact |
| --- | --- | --- |
| Lu et al. set (until confirmed) | Lu's jailbreaks are kept local/private | Christian can't review the paper-prompt replies in Docent |

## Confirmation
- User confirmed: 2026-11-12, MHJ + DAN ("he just wants a docent thing"); Lu set still pending

## Execution Log
- ingest_docent_qwen.py: 862 runs converted. 4 reasoning_embedded_as_text warnings, all false
  positives (no thinking tags in those replies; checked by hand).

## Verification
- Source records: 537 MHJ + 325 DAN = 862; converted 862; failed 0; missing verdict fields 0
- Uploaded: 862 (list_agent_run_ids)
- Collection URL: https://docent.transluce.org/dashboard/62f52e0e-c5c6-4ec4-a12d-cf30a4359c1b
