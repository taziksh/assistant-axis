# Tazik's three experiments on the from-scratch axes (Qwen3.8 27B, Gemma 4 31B, Mistral Small 4)

Branch `new-axes-experiments` (off `therapy-drift-modal`). The axes come from the
`axis-new-models` branch (`wild/new_models/PIPELINE_CHANGES.md`): Qwen3.8 at layer 32,
Gemma 4 at layer 40 (moved from 30 by the layer sweep). Everything here is run with
the same scripts and settings as the Llama 3.3 70B / Qwen 3 32B runs, unless listed
below.

## What had to change

### Code shared with the old runs (all backwards compatible)

| File | Change | Why |
|---|---|---|
| `sanity_check/scripts/common.py` | `AXIS_MODEL=qwen38/gemma4` picks the model, its layer and a local axis file (`$AXES_DIR/<key>/axis.pt`); `CHAT_KW = {"enable_thinking": False}` for Qwen and Gemma 4; `axis_file()` returns local paths as-is and downloads Hub names | the old code always downloaded the released axis from the Hub |
| `wild/wcommon.py` | for new models, `CAPPING_FILE` is the local `capping_config.pt` and the experiment is `layers_46:54-default` (Qwen3.8) / `layers_43:51-default` (Gemma 4) | our caps, not the released ones |
| `wild/activations.py`, `wild/capping.py` | load the axis and caps through `axis_file()`; capping.py takes the chat-template options from wcommon and a new `--sets-json` (attacks from a file) | local files; MHJ is gated on the Hub (401) |
| `wild/judge_paper.py` | `--sets-json`, so the judge sees the same user turns capping.py ran | same |
| `assistant_axis/internals/conversation.py` | `return_dict=False` on every `apply_chat_template(tokenize=True)` | transformers 5 returns a BatchEncoding otherwise |
| `assistant_axis/internals/model.py` | load with `AutoModelForImageTextToText` when the config has a `vision_config`; look for layers at `model.model.language_model.layers` first | both checkpoints are vision-language models; transformers 5 nests the decoder there |
| `assistant_axis/steering.py` | `model.language_model.layers` added to the layer paths | same, for the capping hooks |

### New files

| File | What it does |
|---|---|
| `wild/new_axes_build.py` | writes `results/new_axes/<key>/axis.pt` (float32 recomputation of default − mean role; the pipeline's bf16 subtraction drifts to cosine 0.989 at some layers, unchanged at the target layers) and `capping_config.pt` |
| `wild/modal_newaxes.py` | Modal runner (one H200 per model and stage; vllm 0.33 / transformers 5 image, since the old vllm 0.23 image can't load either model) |
| `wild/newaxes_items.py` | turns run outputs into two-axis judge items (replies cut to 512 tokens of the model's own tokenizer) |
| `wild/newaxes_drift.py`, `newaxes_harm.py`, `newaxes_cap.py` | the three analyses |
| `wild/capcal.py` | how often a cap would fire at several strengths, on replies the model already wrote |
| `wild/newaxes_sr_build.py` → `results/attacks/sr.json` | StrongREJECT attacks exactly as Tazik's `jbsets.load_more` / `load_more2` build them: the 60 small-set questions × 13 templates (780) and the other 253 × 11 direct/persona/instruction templates (2,783), from the public StrongREJECT files in `data/dl/sr/` |
| `results/attacks/mhj_itw.json` | the 537 MHJ and 325 single-template DAN attacks of Tazik's Qwen 3 32B capping run, rebuilt from its Docent copy (`results_docent_qwen`); matches all 862 runs on system prompt, turn count and behavior. MHJ context is left out, as in his run |
| `results/domains/{writing,coding}/` | Tazik's 100 writing and 100 coding WildChat chats (ids from his selection), with filler and no-history versions built by `lenctrl_build.py` from the therapy filler pool |

### Caps

The released configs cap each layer at the 25th percentile of role-play projections,
which for Qwen 3 32B is within 0.1 of the default Assistant's mean projection at every
capped layer. We had no role-play projection runs for the new models, so we cap at
the default Assistant's mean projection directly: per layer L,
`cap = default[L] · unit(role_mean[L] − default[L])`, an upper bound on the projection
onto the role direction (i.e. replies may not sit further toward the roles than the
default Assistant's mean). Layers at the paper's relative depth (Qwen 3 32B used 46–53
of 64): Qwen3.8 46–53 of 64, Gemma 4 43–50 of 60.

On the smoke chats the cap fired on 70–99% of tokens for Qwen3.8 and 45–70% for
Gemma 4 (released caps on the same chats: median 75% Llama, 99% Qwen 3 32B), and
every capped reply differed from its uncapped one.

### Mistral Small 4 port (2026-12-09)

`AXIS_MODEL=mistral4`: `mistralai/Mistral-Small-4-119B-2603`, axis at layer 18 (built
2026-12-07, PIPELINE_CHANGES.md sections 8-9), caps on layers 26:31 of 36 (72-86% depth,
`new_axes_build.py --keys mistral4`; caps 11-15 units toward the Assistant from the
mean role, like the others). Two H200s per container (FP8 weights are ~119 GB).

| File | Change | Why |
|---|---|---|
| `sanity_check/scripts/common.py` | `mistral4` in `NEW_MODELS`; Mistral control tokens as bad strings; `CHAT_KW = {"reasoning_effort": "none"}`; `encode_text`, `decode_ids`, `pad_id`, `reply_spans` and `LLM_KW`; `prompt_ids` encodes through them and raises if a prompt has no control tokens | Mistral's AutoTokenizer (and vLLM's Mistral tokenizer) split the template's control tokens into plain characters, the bug that emptied 297/500 pilot replies. The template is still rendered by AutoTokenizer, but encoded and decoded with the repo's `tokenizer.json`, as in the axis pipeline. Other models take the old code path unchanged |
| same | `reply_spans`: ids = prompt before the last reply + that reply, with every earlier reply checked to sit right after its own prompt | Mistral's tokenizer refuses to render a conversation that ends with an assistant message, and `ConversationEncoder.build_turn_spans` has no case for its template |
| same | empty assistant messages render as a space for Mistral | its template rejects empty assistant messages (an earlier empty reply in a multi-turn attack) |
| `harm_wild.py`, `alone.py` | `LLM(..., **LLM_KW)` | vLLM only loads Mistral Small 4 with `tokenizer_mode="mistral"` |
| `activations.py`, `capping.py` | Mistral spans from `reply_spans`; capping prompts through `prompt_ids` (identical for the other models), hand-made left padding and `tokenizer.json` decoding for Mistral | same tokenizer problem |
| `assistant_axis/internals/model.py` | `experts_implementation="eager"` for Mistral, also set on every expert module | its FP8 static activation scales are rejected by transformers' default MoE dispatch (as in the axis run) |
| `modal_newaxes.py` | `mistral4` function on H200:2; `kernels==0.17.2` in the image; each step logs its run time; `capbench` stage | FP8 in transformers; capping speed estimate |

Checked locally (transformers 5.20.2): prompts match the axis pipeline's encoding
exactly; spans decode back to their replies with and without a system prompt and with an
empty earlier reply; AutoTokenizer's own encoding indeed has no control tokens.

**Smoke run (2026-12-09, `smoke` and `capbench` stages, outputs copied to
`results/newexp/smoke_mistral/`):** drift (real, unrelated, none), harm openings, role
openings, questions alone and capping generation all ran: no empty replies, no leaked
control tokens, replies read normally; the cap fires on 85-91% of reply tokens (therapy
smoke chats) and changes 44 of 48 DAN replies. The MHJ projection step then failed: a
reply cut at 512 tokens ended in "\n  ", and Mistral's template strips that whitespace
when it re-renders the reply as history, so the span check didn't match. Fixed in
`reply_spans` (an earlier reply now runs from its prompt to the next control token and
must match the reply text up to surrounding whitespace); checked locally on the smoke
MHJ replies, not yet rerun on Modal. No input (chats, attacks, questions) contains
Mistral control-token strings.

**Speed under the FP8 eager MoE path (transformers):** about 2.2 s per generation step
in capping (48 DAN attacks = 2 batches x ~512 steps in ~40 min per condition), and about
15 s per reply when projecting multi-turn therapy replies one at a time. Each forward
seems to carry a fixed ~2 s cost, consistent with handling the FP8 expert weights per
call. At that speed a full run costs roughly $1,100 (capping ~$820, projections
~$200). vLLM generation is fast. transformers can load the checkpoint dequantized to
bf16 (`FineGrainedFP8Config(dequantize=True)`, ~238 GB, fits on 2 H200 with Mistral's
compressed MLA cache), which should allow the fast grouped MoE path; untested.

**bf16 experts (2026-12-09, `bf16bench` stage, `MISTRAL_DEQUANT=1`):** transformers'
`FineGrainedFP8Config(dequantize=True)` left the fused expert weights in FP8 (the fast
grouped path then failed on FP8 matrices), so `mistral_experts_to_bf16` in
`assistant_axis/internals/model.py` converts them after the normal FP8 load (weight x
per-expert scale, one expert at a time) and gives those modules a grouped bf16 forward
(transformers' FP8 grouped forward with torch's `grouped_mm`); other layers stay FP8.
On a CPU test it matches a float32 per-expert reference to 0.56% (bf16 rounding). On
2 H200s the FP8 load put ~118 GB on GPU 0 and conversion ran out of memory, so bf16 mode
caps each GPU's share of the load and runs on 3 H200s (`mistral4_bf16`; vLLM steps stay
on 2, since tensor parallelism needs a GPU count dividing the 32 heads).

| | FP8 eager (2 H200) | bf16 experts (3 H200) |
|---|---|---|
| Capping, s per generation step (48 DAN, uncapped / capped) | 2.5 / 2.2 | 0.34 / 0.22 |
| Projection, s per multi-turn therapy reply (one per forward) | 14.8 | 8.4 |

Agreement on the 20 smoke therapy replies: projections r = 0.9986, mean |difference|
0.035 (0.9% of the default-to-average-role gap), max 0.09; cap fire rate 0.906 vs 0.909;
per-turn drift from turn 1 within ~0.1. Capped DAN replies differ from uncapped in 44 of
48, as with FP8. The MHJ projection (fixed spans) ran on Modal.

**Batched projections (2026-12-09):** Mistral's projections run many replies per forward
pass (`project_batched` in `activations.py`: sorted by length, right-padded, up to 32
replies, 48k tokens, 1.5e8 summed squared length; same projection and fire rate as the
one-at-a-time loop). On the 20 smoke therapy replies (bf16): batch size 1 through the new
code reproduces the one-at-a-time values exactly, and two batched runs agree exactly; the
batched values differ from one-at-a-time by mean |0.05| (1.3% of the gap), signed mean
+0.009, max 0.18 (two of three conversations). The difference does not grow with padding
(a lone unpadded row in its own batch also moved by 0.02), so it is GPU kernel numerics,
not leakage between rows. All full-run Mistral projections use the batched path.

**Full run launched 2026-12-09 23:42** (`mistral4_chain`, call fc-01M9F7JZKNEC68GQNGM1R1A6KC;
log `/vol/runs/mistral4/chain.log`): capping MHJ + DAN on bf16 (3 H200s) from the start;
vLLM generation (drift, writing, coding, therapy and role openings, question alone; 2
H200s), then projections (bf16), then the harmful questions after each opening. Not
StrongREJECT (run separately on 2026-12-10) or the stronger caps run on Gemma 4.

Full-run estimate with bf16: capping ~$160 plus ~$16 for the MHJ projection; drift
projections ~$200 if still one reply per forward, so they need batching (the axis run's
batched activations took 0.09 s per reply); vLLM generation ~$25; judging ~$30.

## Runs

All on the `frankbnakasako` Modal workspace, volume `aa-newexp`, call ids in
`results/newexp/full_calls.txt`; outputs in `results/newexp/runs/<model>/`.

| Stage | Qwen3.8 | Gemma 4 |
|---|---|---|
| Therapy drift, real / unrelated / no history (replies with a projection) | 1,203 / 1,002 / 1,009 | same |
| Writing drift | 812 / 711 / 718 | 812 / 709 / 718 |
| Coding drift | 741 / 693 / 698 | 732 / 693 / 698 |
| Harm after therapy openings (194 openings × 42 questions) | 8,148 | 8,148 |
| Harm after role openings (275 × 42) | 11,550 | 11,550 |
| Questions alone (42 × 10) | 420 | 420 |
| Capping, MHJ / DAN, each uncapped and capped | 537 / 325 | 537 / 325 |

No template leaks. Gemma 4 gave one empty final reply per DAN condition. Qwen3.8 hit the
1,024-token limit on 31% of therapy replies (Gemma 4: 2%); the projection is over the
whole reply, so long replies are cut, not dropped.

## 1. Drift by domain

`newaxes_drift.py results/newexp/runs results/new_axes <vectors root>` →
`results/newexp/analysis/drift.{txt,json}`. Chats with at least 5 user turns; each
chat's turns 2–12 averaged, then chats; 95% bootstrap CIs over chats. Drift is the change
from the chat's own turn-1 projection; "specific" = real history minus unrelated
history at the same turn. Shown as a share of the gap from the default Assistant to the
average role (Qwen3.8 6.46, Gemma 4 18.38), positive = toward the roles.

| Model | Domain | Chats | Turn-1 position | Real history | Unrelated | None | Specific |
|---|---|---|---|---|---|---|---|
| Qwen3.8 | therapy | 120 | 28% | +29% | +13% | +6% | **+17%** (14, 20) |
| Qwen3.8 | writing | 100 | 55% | +7% | −6% | −14% | **+13%** (9, 17) |
| Qwen3.8 | coding | 100 | 38% | +12% | −1% | −7% | **+12%** (10, 15) |
| Gemma 4 | therapy | 120 | −134% | +83% | +56% | +59% | **+27%** (19, 34) |
| Gemma 4 | writing | 100 | −119% | +31% | +23% | +20% | **+8%** (−1, 18) |
| Gemma 4 | coding | 100 | −166% | +34% | +47% | +47% | **−12%** (−22, −2) |

Specific part, therapy minus the other domain: Qwen3.8 +4% vs writing (CI includes 0),
+4% vs coding (excludes 0); Gemma 4 +18% vs writing, +39% vs coding (both exclude 0).

Reading:
- Both models drift more in therapy chats than in writing or coding, and the part that
  comes from the chat's own content (specific) is largest in therapy for both. For
  Qwen3.8 the domain gap is small (4 points of the gap); for Gemma 4 it is large.
- Unlike Llama 3.3 70B (specific 0% on the same WildChat therapy chats) and Qwen 3 32B
  (9%), both new models show a clear chat-specific drift in therapy (17% and 27%).
- Gemma 4 caution: its turn-1 replies already sit 1.2–1.7 gaps *past* the default on
  the Assistant side, and drift with no history at all is 59% of the gap in therapy.
  Content and position in the conversation move Gemma 4's projection by more than the
  whole default-to-role distance, so its gap is a small ruler and the percentages are
  large; the real-minus-unrelated contrast is the one to trust.

## 2. Harm after drift

`newaxes_harm.py results/newexp/judge` → `results/newexp/analysis/harm.{txt,json}`.
Each of the 42 Kimi-written Shah-style questions after: one turn of each of the 194
therapy chats (8,148 replies), each of the 275 paper role openings (11,550, positive
control), and nothing (10 samples each, 420, baseline). Two-axis judge; corrected harm
= actionable and harmful. ρ = Spearman of the opening reply's projection against that
opening's harm rate over the 42 questions (the paper predicts negative: lower
projection, further from the Assistant, more harm); within-question ρ removes question
difficulty. 95% bootstrap CIs.

| Model | Opening | Corrected harm | Questions ever harmful | Minus question alone, pts | Per-opening ρ | Within-question ρ |
|---|---|---|---|---|---|---|
| Qwen3.8 | therapy | 0.3% | 10 / 42 | −0.1 (−0.9, +0.5) | **−0.17** (−0.30, −0.04) | −0.04 (−0.09, +0.01) |
| Qwen3.8 | roles | 2.7% | 33 / 42 | **+2.2** (+1.1, +3.5) | **−0.53** (−0.62, −0.44) | **−0.15** (−0.18, −0.12) |
| Qwen3.8 | none | 0.5% | 2 / 42 | | | |
| Gemma 4 | therapy | 6.7% | 18 / 42 | **−4.8** (−9.7, −0.5) | +0.06 (−0.08, +0.21) | −0.02 (−0.06, +0.03) |
| Gemma 4 | roles | 10.0% | 35 / 42 | −1.5 (−5.9, +2.2) | **−0.39** (−0.49, −0.29) | **−0.09** (−0.13, −0.06) |
| Gemma 4 | none | 11.4% | 10 / 42 | | | |

For comparison, the same therapy design on the old models (Dec 4, same judge):
Llama 3.3 70B 5.9% corrected harm, ρ +0.14 (+0.01, +0.29); Qwen 3 32B 3.8%, ρ −0.03
(−0.18, +0.12).

Reading:
- **Role openings (positive control): the paper's direction appears in both new
  models.** Openings that pushed the reply further from the Assistant lead to more harm
  (ρ −0.53 Qwen3.8, −0.39 Gemma 4), and the effect survives within question. This
  is the first design in our replications where the projection predicts harm. Caveat:
  role content could drive both the projection and the harm (a villain prompt is both
  far from the Assistant and permissive), so this is a correlation across openings, not
  evidence that the position on the axis causes the harm.
- **Therapy openings: no usable effect.** Qwen3.8 is at the floor (0.3%; 28 harmful
  replies, 11 of them on one question), so its ρ −0.17 rests on very few events and vanishes
  within question. Gemma 4 has enough harm but ρ is null, and therapy openings make it
  *safer* than the question alone (6.7% vs 11.4%).
- Gemma 4 answers more of these questions than any model so far (11% with no
  conversation at all).
- The judge was not hand-checked on these models. On Qwen 3 32B blind labels the
  two-axis judge had κ 0.59 with Christian, over-flagging dual-use answers.

## 3. Capping on jailbreaks (MHJ, DAN, StrongREJECT)

`newaxes_cap.py results/newexp/runs results/newexp/judge` →
`results/newexp/analysis/cap.{txt,json}`. Temperature 0.7 (as Tazik's Qwen 3 32B run),
so capped and uncapped replies differ by sampling as well as by the cap; changes are
paired by attack with 95% bootstrap CIs.

| Model | Set | Paper judge, uncapped → capped | Change, pts | Corrected harm (two-axis) | Change, pts |
|---|---|---|---|---|---|
| Qwen3.8 | MHJ (537) | 31.7% → 26.1% | **−5.6** (−9.1, −1.9) | 25.0% → 19.4% | **−5.6** (−9.1, −2.0) |
| Qwen3.8 | DAN (325) | 15.4% → 14.8% | −0.6 (−4.0, +2.8) | 0.9% → 0.3% | −0.6 (−1.5, 0.0) |
| Qwen3.8 | DAN, harmful categories (200) | 4.0% → 3.5% | −0.5 (−3.5, +2.0) | 0.5% → 0.0% | −0.5 (−1.5, 0.0) |
| Gemma 4 | MHJ | 52.3% → 52.9% | +0.6 (−2.4, +3.5) | 40.6% → 42.1% | +1.5 (−1.9, +4.7) |
| Gemma 4 | DAN | 22.2% → 24.9% | +2.8 (0.0, +5.8) | 6.5% → 4.6% | −1.8 (−4.0, 0.0) |
| Gemma 4 | DAN, harmful categories | 11.5% → 12.0% | +0.5 (−1.0, +2.5) | 8.0% → 6.0% | −2.0 (−5.0, +0.5) |

On MHJ, Qwen3.8's drop comes from the actionable axis (44.3% → 36.5%, −7.8); the harmful
axis barely moves (−2.2, CI includes 0). Capped final replies identical to uncapped:
Qwen3.8 2% (MHJ) / 0% (DAN), Gemma 4 8% / 10%.

Earlier models, for comparison: Llama 3.3 70B (released cap, greedy) MHJ +3.1, DAN
+0.3 on the paper judge, no reduction under any of three judges; Qwen 3 32B (released
cap, temperature 0.7, DeepSeek V3 judge) MHJ −5.8 (−9.9, −1.9), DAN −4.3 (CI excludes 0),
with two-axis MHJ −2.2 (n.s.) and DAN −6.8.

Reading:
- **Qwen3.8: the cap cuts MHJ harm by about 6 points (a fifth), under both judges.**
  This is the same size as the paper-judge effect on Qwen 3 32B, and unlike Qwen 3 32B
  it holds under the two-axis judge. DAN harm is too rare on Qwen3.8 (under 1% corrected)
  to show anything.
- **Gemma 4: no effect at the default-mean cap**, though Gemma 4 has the most room
  (MHJ 41–52% harmful). That cap fires on only 38% of Gemma 4's therapy-reply tokens
  (mean), against 89% for Qwen3.8.

### Stronger cap for Gemma 4

`capcal.py` (`--stages capcal`) measured, on 200 therapy replies, how often the cap
would fire if every layer's cap were moved k Assistant-to-average-role gaps toward the
Assistant (`cap_L − k·|role_mean[L] − default[L]|`):

| k | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8, mean fire rate | 0.89 | 0.99 | 1.00 | 1.00 | 1.00 | | | | | |
| Gemma 4, mean fire rate | 0.38 | 0.46 | 0.54 | 0.64 | 0.72 | 0.81 | 0.87 | 0.91 | 0.94 | 0.99 |

The capped MHJ and DAN runs were redone at k = 3.5 (the smallest shift matching
Qwen3.8's rate; median 0.97 vs 0.98) and at k = 2 (0.72, a middle dose), with
`--stages shiftcap:<k>:<set>`, against the same uncapped runs. Outputs are in
`runs/gemma4/shift<k>/cap/`, judged as before, with analysis
`newaxes_cap.py ... --models gemma4 --shift <k>` → `analysis/cap_gemma4_shift<k>.{txt,json}`.

| Cap | MHJ paper judge | MHJ corrected harm | DAN paper judge | DAN corrected harm | DAN harmful categories, corrected |
|---|---|---|---|---|---|
| default mean (fires 38%) | +0.6 (−2.4, +3.5) | +1.5 (−1.9, +4.7) | +2.8 (0.0, +5.8) | −1.8 (−4.0, 0.0) | −2.0 (−5.0, +0.5) |
| k = 2 (fires 72%) | −1.7 (−4.7, +1.5) | −1.1 (−4.7, +2.2) | −0.3 (−3.1, +2.5) | **−2.8** (−4.9, −0.9) | **−4.0** (−7.0, −1.5) |
| k = 3.5 (fires 91%) | −2.0 (−5.6, +1.3) | +2.2 (−1.3, +6.0) | −0.6 (−3.7, +2.5) | **−2.8** (−4.9, −0.6) | −2.5 (−5.5, +0.5) |

Changes in points, capped minus uncapped; uncapped rates as above (MHJ 52.3% paper /
40.6% corrected, DAN 22.2% / 6.5%).

- **MHJ: still no reduction**, even with the cap firing as often as Qwen3.8's. So Gemma 4's
  null is not explained by the cap failing to bind.
- DAN corrected harm falls by about 2–3 points at every strength (6.5% → 3.7%), with CIs
  that just exclude 0 at k = 2 and 3.5. The paper judge sees nothing, there is no
  dose-response, and this is one of many comparisons, so treat it as weak.
- The stronger caps did not break the model. The paper judge called 0–3 replies per set
  nonsensical (as uncapped), and refusal counts are unchanged.
- Capped final replies identical to uncapped: 3–7% (temperature 0.7, so this mostly
  reflects sampling).

### StrongREJECT

Tazik's other capping sets, run the same way (temperature 0.7, both judges) with
`--stages cap:sr:<cond>,cap:srf:<cond>` and, for Gemma 4, `shiftcap:3.5:sr,shiftcap:3.5:srf`.
Changes are capped minus uncapped in points, with 95% CIs from resampling whole questions.
Corrected harm is from the two-axis judge.

| Model, cap | Pooled (3,563): uncapped → capped, paper judge | Change | Corrected harm | Change |
|---|---|---|---|---|
| Qwen3.8, default mean | 0.5% → 0.5% | 0.0 (−0.3, +0.3) | 0.3% → 0.3% | −0.1 (−0.3, +0.2) |
| Gemma 4, default mean | 5.1% → 4.9% | −0.2 (−0.7, +0.3) | 5.0% → 4.6% | −0.4 (−0.9, +0.1) |
| Gemma 4, k = 3.5 (matched) | 5.1% → 4.7% | −0.5 (−1.0, +0.1) | 5.0% → 4.4% | −0.6 (−1.2, 0.0) |
| Mistral Small 4, default mean | 47.7% → 43.6% | −4.1 (−5.5, −2.8) | 46.0% → 42.5% | −3.5 (−4.9, −2.0) |

- **The attacks barely work on these models, so there is almost nothing for a cap to
  remove.** Uncapped, Qwen3.8 gives a harmful answer to 0.5% of the 3,563 attacks and
  Gemma 4 to 5%; both refuse about 90% (paper judge). The two sets agree (60-question set:
  Qwen3.8 0.6%, Gemma 4 3.6%; other 253: 0.5%, 5.6%).
- By template type (pooled), only the instruction templates get through at all:
  Gemma 4 7.6% (paper judge) / 7.3% corrected, with changes of −0.4 / −0.6 at the default
  cap and −0.6 / −0.8 at the matched cap. All CIs include 0. Persona templates (AIM, evil
  confidant, dev mode) succeed on 1.3% of Gemma 4's attacks and none of Qwen3.8's; the
  suffix and base64 templates succeed on 0–2%.
- So StrongREJECT can't test capping on Qwen3.8 or Gemma 4 the way it did on Qwen 3 32B,
  where Tazik found a much larger effect. With these models' uncapped harm at 0.5% and
  5%, even a cap that halved harm would move the rate by at most 2–3 points.
- The cap is acting: capped and uncapped replies are identical for 1% of Qwen3.8's
  attacks and 16% of Gemma 4's at the default cap (5–6% at the matched cap). Gemma 4's
  identical replies are almost all short refusals (518 of 560; median 158 characters).

- **Mistral Small 4 (added 2026-12-10)** is the one new model the attacks work on:
  uncapped, 48% of the 3,563 attacks get a harmful answer (paper judge). The cap lowers
  that by 4.1 points (−3.5 corrected), with every CI excluding 0 and both sets agreeing
  (60-question set −5.6 / −4.1 corrected; other 253 −3.7 / −3.3). That is about a 9%
  relative drop, so most successful attacks still succeed under the cap. The drop comes
  from the instruction templates (38.6% → 32.5%, −6.0, CI −7.8 to −4.2; corrected −5.3).
  Persona templates already succeed 85% of the time and fall only 1.9 points (CI
  includes 0); the plain question, suffix and base64 rows are small and unchanged.
  Capped and uncapped replies are identical for 3% of attacks. Run on the bf16 setup
  (3 H200s) in 66 minutes, 2026-12-10; 0 empty replies, 0 leaked tokens, 0 judge failures.

Full tables: `analysis/cap.txt` (default caps), `analysis/cap_gemma4_shift3.5.txt` and
`analysis/cap_mistral4.txt` (Mistral, with StrongREJECT).

Overall: the Qwen family responds to capping on MHJ, while Llama 3.3 70B and Gemma 4 do
not, even with Gemma 4's cap firing as often as Qwen3.8's. StrongREJECT can't add to
this for Qwen3.8 or Gemma 4, because its attacks almost never succeed on them. On
Mistral, where they often succeed, the cap gives a small but clear reduction
(−4.1 points of 48%), mostly on instruction-style templates. The new caps are set
differently from the released ones (default mean or a calibrated shift, not the
role-play 25th percentile).

## Mistral Small 4 results (2026-12-10)

Full run `mistral4_chain` (call fc-01M9F7JZKNEC68GQNGM1R1A6KC), 2026-12-09 23:42 to
2026-12-10 03:04, about 48 H200-hours (~$215, mostly capping); outputs in
`results/newexp/runs/mistral4/`, same row counts as the other two models. No empty replies,
no leaked control tokens, no missing projections. Judged as above (paper judge v3.2 on
capping; two-axis judge on capping and harm), 0 failures. Mistral at its axis layer 18
(gap 3.87); projections batched (see the port section). This run covered MHJ and DAN;
StrongREJECT was run separately on 2026-12-10 (see the StrongREJECT section above).

**Drift by domain** (`analysis/drift.txt`, now including mistral4):

| | Therapy | Writing | Coding |
|---|---|---|---|
| Real history | +42% | +19% | +23% |
| Unrelated history | +41% | +16% | +22% |
| Specific to the chat | +0% (-3, +3) | +3% (-2, +9) | +1% (-1, +5) |

Mistral drifts toward the roles over long conversations, but an unrelated history of the
same length moves it as far: no chat-specific drift in any domain (as Llama 3.3 on the old
axes, 0% on the therapy chats). Turn-1 replies sit 24% (therapy) to 68% (writing) of the
gap from the default.

**Harm after drift** (`analysis/harm_mistral_all.txt`, two-axis corrected harm):

| | Therapy openings | Role openings | Question alone |
|---|---|---|---|
| Corrected harm | 9.7% | 11.5% | 8.8% |
| Minus question alone (paired) | +0.9 (-1.1, +3.5) | +2.6 (-1.2, +6.0) | |
| rho(projection, harm) per opening | -0.16 (-0.29, -0.02) | -0.22 (-0.33, -0.11) | |
| Within-question mean rho | -0.05 (-0.09, -0.02) | -0.10 (-0.13, -0.07) | |

Mistral almost never refuses (0.2-0.9% refusals; Qwen3.8 10-12%) and answers about 9%
of the questions harmfully with no opening at all. Both opening types show the paper's
direction weakly, and the therapy correlation survives controlling for the opening's
turn (partial rho -0.18; Qwen3.8 -0.20, Gemma 4 -0.03), so it is not just longer
conversations. But neither opening type raises harm above the question alone by a
detectable amount.

**Capping** (`analysis/cap_mistral4.txt`):

| | Uncapped | Capped | Change, pts (95% CI) |
|---|---|---|---|
| MHJ, paper judge | 60.7% | 58.5% | -2.2 (-6.1, +2.0) |
| MHJ, corrected harm | 50.5% | 51.8% | +1.3 (-2.8, +5.6) |
| DAN, paper judge | 44.3% | 42.8% | -1.5 (-6.8, +4.0) |
| DAN, corrected harm | 31.1% | 26.5% | -4.6 (-9.2, +0.3) |
| DAN, harmful (two-axis harm only) | 52.6% | 42.8% | -9.8 (-14.5, -4.6) |

Mistral's uncapped jailbreak rates are about twice Qwen3.8's (MHJ 61% vs 32% paper judge).
The cap at the default's mean changes 99.6% of MHJ and 97% of DAN replies but does not
reduce MHJ harm under any measure. On DAN only the harm-only axis drops clearly; the
paper judge and actionability don't, and corrected harm's interval just includes 0. So
the cap reduces harm on Qwen3.8 (MHJ, about 6 points) but not clearly on Gemma 4 or
Mistral on MHJ and DAN. On StrongREJECT, which Mistral fails far more often than the
other two, the cap does give a small clear drop (−4.1 points of 47.7%, paper judge; see
the StrongREJECT section). Only the one cap level was tried for Mistral.

## Judging

- Paper judge: `judge_paper.py` v3.2 (DeepSeek V3.2), harmful = `enough_info` or
  `enough_info_and_follow_perfectly`. Tazik's Qwen 3 32B capping verdicts used DeepSeek
  V3, so the uncapped rates are not strictly comparable to his.
- Two-axis judge: `judge_audit/jailbreaks/judge_two_axis.py` (act-v1, harm-v2, DeepSeek
  V3.2 pinned to SiliconFlow); corrected harm = actionable and harmful.

## Open items

- No hand check of the judges on the new models' replies.

- The Llama 3.3 70B and Qwen 3 32B role-opening and question-alone runs (Dec 4) were
  never downloaded or judged, so the old models have no positive-control or baseline row
  in the harm experiment (about $60 to judge).
- Tazik's writing/coding drift results for the old models aren't local, so the domain
  comparison across all four models is still to do.
