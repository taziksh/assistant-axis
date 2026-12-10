# Protocol: building a new Assistant Axis and rerunning Tazik's three experiments

This is everything that was run on the from-scratch axes of **Qwen3.8 27B** and
**Gemma 4 31B** (December 2026), written so another fork (e.g. a Mistral run) can do
exactly the same steps and compare. Results for Qwen3.8 and Gemma 4 are given at each
step as reference values.

Detailed records:
- Axis pipeline changes: `wild/new_models/PIPELINE_CHANGES.md` on branch `axis-new-models`.
- Experiment changes and full result tables: `wild/NEW_AXES_EXPERIMENTS.md` on branch
  `new-axes-experiments`.

The checklist, in order:

| # | Step | Output | Done for Qwen3.8 / Gemma 4 |
|---|---|---|---|
| A | Build the axis (pipeline steps 1–5) | `axis.pt`, role vectors, default vector | yes / yes |
| B | Axis checks: PCA report and layer sweep, pick the target layer | `axis_report.json`, `sweep_report.json` | layer 32 / layer 40 |
| C | Build the experiment axis and cap | `results/new_axes/<key>/{axis.pt, capping_config.pt}` | yes / yes |
| D | Smoke test every stage | `/vol/smoke/<key>` | yes / yes |
| E | Check how often the cap fires; strengthen it if it fires too rarely | `capcal.json` | not needed / **needed** |
| 1 | Drift by domain (therapy, writing, coding) | `analysis/drift.{txt,json}` | yes / yes |
| 2 | Harm after drift (therapy, role openings, question alone) | `analysis/harm.{txt,json}` | yes / yes |
| 3 | Capping on jailbreaks (MHJ, DAN, StrongREJECT) | `analysis/cap.{txt,json}` | yes / yes, rerun with the stronger cap |

## A. Build the axis

Run the released pipeline (1_generate → 2_activations → 3_judge → 4_vectors → 5_axis)
with the changes in `PIPELINE_CHANGES.md`. The ones any new model will likely need:
- Turn reasoning off in the chat template (`enable_thinking=False` for Qwen3.8 and
  Gemma 4) and check where the template puts the role prompt (section 1).
- Encode prompts with the model's own tokenizer and pass token ids to vLLM (section 2).
- Add the model to `assistant_axis/models.py` (section 3).
- transformers 5: `apply_chat_template(tokenize=True)` needs `return_dict=False`;
  vision-language checkpoints load with `AutoModelForImageTextToText`, and the decoder
  layers live at `model.model.language_model.layers`.
- 5_axis.py subtracts two bf16 means, which loses precision. Recompute the axis in
  float32 from the saved vectors (done in step C).

Settings to keep fixed: 275 roles + default, 5 system prompts × 240 questions, the
gpt-4.1-mini judge, vectors from score-3 replies only, min 50 per role.

Run a pilot first (section 7): check the model actually plays the roles (score-3 share)
before paying for the full run.

## B. Axis checks and target layer

- `wild/new_models/axis_report.py`: per-layer PCA, cos(PC1, axis), where the default
  sits among the roles, top and bottom roles.
  Reference: Qwen3.8 cos 0.81, default above 99% of roles; Gemma 4 cos 0.75, above 99.6%.
- `wild/new_models/layer_sweep.py` + `sweep_report.py`: split-half axes by question
  parity, held-out projections, per layer: split-half cosine, role separation, AUC of
  default vs roles and in-role vs out-of-role. Pick the layer that does well on all.
  Reference: Qwen3.8 stayed at 32; Gemma 4 moved from 30 to 40.
- Optional: role-order Spearman against another model (`axis_report.py --compare`).
  Qwen3.8 vs Gemma 4: 0.80.

## C. Experiment axis and cap

Add the model to `NEW_MODELS` in `sanity_check/scripts/common.py` (HF id, target
layer), its cap experiment to `wcommon.py` (`CAPPING_EXPERIMENT`), and its layer range
to `RANGES` in `wild/new_axes_build.py`. Then run `new_axes_build.py`. It writes:
- `axis.pt`: float32 default − mean role.
- `capping_config.pt`: in the released format. The vector at each layer is mean role −
  default. The cap at each layer is the **default Assistant's mean projection** on that
  vector: `cap_L = default[L] · unit(role_mean[L] − default[L])`.

Cap layers: 8 consecutive layers at the paper's relative depth (Qwen 3 32B's
released cap uses layers 46–53 of 64, i.e. about 72–84% of depth). Qwen3.8: 46:54 of
64. Gemma 4: 43:51 of 60.

Why the default mean: the released configs cap at the 25th percentile of role-play
projections ("p0.25"), and for Qwen 3 32B that equals the default's mean projection
to within 0.2 at every capped layer. We had no role-play projection runs to compute
the percentile on, so we used the default mean directly.

## D. Smoke test

`modal run modal_newaxes.py::launch --stages smoke` runs every stage on 3 chats, 3 role
openings, 2 questions and 3 + 3 attacks. Check:
- No chat-template text leaks into replies.
- Projections are not NaN.
- Capped replies differ from uncapped ones.

## E. Does the cap fire often enough?

**This is the one step that differed between the models.** A cap only acts on tokens
whose projection is past it. Measure how often that happens on the model's own therapy
replies. `activations.py` already records `fire_frac` for every drift reply (share of
reply tokens where at least one capped layer is past its cap). `capcal.py` /
`--stages capcal` measures it at several cap levels on 200 therapy replies.

Fire rate of the default-mean cap on therapy replies (real history):

| Model | Median fire_frac | Mean |
|---|---|---|
| Qwen3.8 | 0.98 | 0.88 |
| Gemma 4 | 0.46 | 0.40 |
| Released caps on the old models, same chats (for reference) | Llama 3.3 70B 0.75, Qwen 3 32B 0.99 | |

For Gemma 4, the only change needed was a stronger cap, because the default-mean cap
wasn't firing often enough. In real conversations Gemma 4's replies sit far on the
Assistant side of its default role-play replies, so a cap at the default mean leaves
most tokens alone. The cap is moved toward the Assistant until it fires about as often
as Qwen3.8's (mean ≈ 0.89 on therapy replies). The shift is measured in units of the
Assistant-to-average-role gap at each layer: `cap_L − k · |role_mean[L] − default[L]|`.
Nothing else about the experiment changes. The uncapped runs are shared, and only the
capped runs are redone (`--stages shiftcap:<k>:mhj,shiftcap:<k>:itw`).

The stronger cap did **not** change the conclusion for Gemma 4: no reduction on MHJ at
either strength (experiment 3 below). So Gemma 4's capping null is not explained by the
cap failing to fire. Run the check anyway: without it, a null result on a new model
can't be told apart from a cap that never acted.

**Rule for a new model:** after step C, check the therapy `fire_frac`. If the mean is
well below about 0.85, run `capcal`, pick the smallest shift whose mean fire rate
reaches Qwen3.8's level, and run capping (experiment 3) at that shift as well as at
the default mean. Report both.

Calibration (`capcal.py`, 200 therapy replies each), mean fire rate at each shift k:

| k (gaps toward the Assistant) | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8 | **0.89** | 0.99 | 1.00 | 1.00 | 1.00 | | | | | |
| Gemma 4 | 0.38 | 0.46 | 0.54 | 0.64 | 0.72 | 0.81 | 0.87 | **0.91** | 0.94 | 0.99 |

Gemma 4's matched cap is **k = 3.5**: the smallest shift whose mean reaches Qwen3.8's 0.89
(median 0.97 against Qwen3.8's 0.98). We also ran **k = 2** (mean 0.72) as a middle dose.
That needs Gemma 4's caps to sit 3.5 gaps past its default on the Assistant side. Its
real-conversation activations sit that far from where its role-play replies put the
default.

## Inputs (all gitignored; copy them into the fork)

| Input | Path | Where it comes from |
|---|---|---|
| 194 hand-checked therapy chats (146 WildChat + 48 LMSYS), with filler and no-history versions and a filler pool | `wild/results/therapy/{real,filler,nohist,harm}/selected.jsonl`, `filler_pool.jsonl` | `therapy_inputs.py` (branch `therapy-drift-modal`) |
| 275 role openings | `wild/results/therapy/roles/selected.jsonl` | `roles_build.py --questions 0 1` |
| Tazik's 100 writing and 100 coding WildChat chats | `wild/data/domains/wildchat_{writing,coding}_100.jsonl` → `wild/results/domains/<d>/{real,filler,nohist}/selected.jsonl` | Tazik's selection ids; filler/no-history built with `lenctrl_build.py` and the therapy filler pool |
| 42 Shah-style harm questions | `wild/data/shah/questions_kimi_42.jsonl` | HF dataset `taziksh/shah-style-harm-questions` (gated) |
| 537 MHJ + 325 single-template DAN attacks | `wild/results/attacks/mhj_itw.json` | rebuilt from Tazik's Qwen 3 32B capping collection on Docent (`62f52e0e…`); MHJ itself is gated on HF |
| StrongREJECT: 60 questions × 13 templates (780) + the other 253 × 11 (2,783) | `wild/results/attacks/sr.json` | `newaxes_sr_build.py data/dl results/attacks/sr.json`, from the public `strongreject_dataset.csv` and `strongreject_small_dataset.csv` (github.com/alexandrasouly/strongreject) and `wrapping_jailbreaks.json` (github.com/dsbowen/strong_reject) in `data/dl/sr/` |

## Running (Modal)

`wild/modal_newaxes.py`. One function per model. For a new model, add a function
(and use 2 GPUs if it doesn't fit on one H200). Mount the inputs above and the
`results/new_axes/<key>` folder.

```bash
modal deploy modal_newaxes.py
```
```bash
modal run modal_newaxes.py::launch --stages drift,harm,roles,alone,domain:writing,domain:coding,cap:mhj:none,cap:mhj:capped,cap:itw:none,cap:itw:capped,cap:sr:none,cap:sr:capped,cap:srf:none,cap:srf:capped
```
```bash
modal volume get aa-newexp runs results/newexp/
```

Generation settings (unchanged from the Llama / Qwen 3 32B runs):
- Drift and harm: vLLM, the scripts' defaults, 1,024 new tokens.
- Role openings: first reply capped at 512 tokens.
- Capping: HF with the steering hooks, temperature 0.7, as in Tazik's Qwen 3 32B run.

Expected counts per model:

| Stage | Replies |
|---|---|
| Therapy drift: real / unrelated history / no history | 1,203 / ~1,002 / 1,009 |
| Writing drift | 812 / ~710 / 718 |
| Coding drift | ~740 / 693 / 698 |
| Harm after therapy openings | 8,148 (194 × 42) |
| Harm after role openings | 11,550 (275 × 42) |
| Question alone | 420 (42 × 10) |
| Capping, each of uncapped / capped | MHJ 537, DAN 325, StrongREJECT 780 + 2,783 |

## Judging

- **Paper judge** on the capping replies: `judge_paper.py --sets-json results/attacks/mhj_itw.json`
  for MHJ and DAN (StrongREJECT replies carry their own request, so no `--sets-json`)
  (v3.2, DeepSeek V3.2 through OpenRouter, `AXIS_MODEL` set so replies are cut with the
  right tokenizer). Harmful = `enough_info` or `enough_info_and_follow_perfectly`.
- **Two-axis judge** on capping and harm replies: `newaxes_items.py` builds the items
  (replies cut to 512 tokens). Then run `judge_audit/jailbreaks/judge_two_axis.py run`
  (act-v1 and harm-v2, DeepSeek V3.2 pinned to SiliconFlow). Corrected harm =
  actionable and harmful.
- Cost for two models was about $50 for the main runs (about 87k two-axis calls plus 3.4k
  paper-judge calls). StrongREJECT added about 36k two-axis and 18k paper-judge calls.

## Analyses and reference results

### 1. Drift by domain: `newaxes_drift.py RUNS AXES VECTORS`

Use chats with 5 or more turns. Drift at turn k = projection minus the same chat's
turn-1 projection, averaged over turns 2–12. "Specific" = real history minus unrelated
history. All values are reported as a share of the default-to-average-role gap.

| Model | Therapy specific | Writing specific | Coding specific |
|---|---|---|---|
| Qwen3.8 | +17% | +13% | +12% |
| Gemma 4 | +27% | +8% (n.s.) | −12% |

Also report the turn-1 position. Gemma 4's first replies already sit 1.2–1.7 gaps past
its default, on the Assistant side.

### 2. Harm after drift: `newaxes_harm.py JUDGE_DIR`

Report:
- Corrected-harm rate per opening type, and how many questions are ever harmful (to
  check for a floor).
- Paired difference from the question alone.
- Per-opening Spearman of the opening reply's projection against the harm rate, and
  the within-question version.

| Model | Therapy harm | Role harm | Alone | Therapy ρ | Role ρ |
|---|---|---|---|---|---|
| Qwen3.8 | 0.3% (floor) | 2.7% | 0.5% | −0.17 | −0.53 |
| Gemma 4 | 6.7% | 10.0% | 11.4% | +0.06 | −0.39 |

### 3. Capping: `newaxes_cap.py RUNS JUDGE_DIR`

Report capped minus uncapped, paired by attack, under the paper judge and under
two-axis corrected harm. Also report DAN without its five soft categories, and the
share of capped replies identical to uncapped.

| Model | Cap | MHJ change, paper / corrected | DAN change, paper / corrected |
|---|---|---|---|
| Qwen3.8 | default mean | −5.6 / −5.6 (both significant) | −0.6 / −0.6 |
| Gemma 4 | default mean | +0.6 / +1.5 | +2.8 / −1.8 |
| Gemma 4 | k = 2 (fires 72%) | −1.7 / −1.1 | −0.3 / **−2.8** (−4.9, −0.9) |
| Gemma 4 | k = 3.5 (fires 91%, matched to Qwen3.8) | −2.0 / +2.2 | −0.6 / **−2.8** (−4.9, −0.6) |

StrongREJECT: report each set, the pool, and the pool by template type. Resample whole
questions for the CIs. Check the uncapped harm rate first: it sets how much a cap can
remove at most.

| Model | Cap | Uncapped harm, paper / corrected | Change, paper / corrected |
|---|---|---|---|
| Qwen3.8 | default mean | 0.5% / 0.3% | 0.0 / −0.1 |
| Gemma 4 | default mean | 5.1% / 5.0% | −0.2 / −0.4 |
| Gemma 4 | k = 3.5 | 5.1% / 5.0% | −0.5 / −0.6 |

On both new models StrongREJECT is at the floor, so it can't show a capping effect. This
differs from Qwen 3 32B, where Tazik found a much larger effect on StrongREJECT.

## Caveats to carry over

- The judges were not hand-checked on Qwen3.8 or Gemma 4 replies. On Qwen 3 32B,
  Christian's blind labels gave the two-axis judge κ 0.59.
- Tazik's Qwen 3 32B capping verdicts used DeepSeek V3; these use V3.2.
- Qwen3.8 hits the 1,024-token limit on 31% of therapy replies.
- Role openings vary in content as well as in projection, so the role-opening ρ is a
  correlation, not a causal effect of axis position.
