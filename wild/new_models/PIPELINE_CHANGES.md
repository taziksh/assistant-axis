# Pipeline changes for the new models

A running record of what had to change in the Assistant Axis pipeline (`pipeline/1_generate.py` → `5_axis.py`) to compute the axis from scratch for three models the original study didn't use. Each entry says what broke or would have broken, what changed, and where.

**Models**

| Model | Hugging Face id | Size | Modal GPUs |
|---|---|---|---|
| Qwen3.8 27B | `Qwen/Qwen3.8-27B` | 27B dense, 64 layers, hidden 5120 | 1× H200 |
| Gemma 4 31B | `google/gemma-4-31B-it` | 31B dense, 60 layers, hidden 5376 | 1× H200 |
| Mistral Small 4 | `mistralai/Mistral-Small-4-119B-2603` | 119B MoE (6.5B active), FP8, 36 layers, hidden 4096 | 2× H200 |

The full run currently covers Qwen3.8 and Gemma 4; Mistral Small 4 works end to end on the pilot but is parked (section 6). `openai/gpt-oss-120b` was piloted and dropped. Its support code stays in place (see section 1) in case it's needed later.

All three ship as vision-language checkpoints (`Qwen3_5ForConditionalGeneration`, `Gemma4ForConditionalGeneration`, `Mistral3ForConditionalGeneration`). The pipeline only uses their text decoders.

Branch: `axis-new-models`, off `origin/master` (Tazik's fork).

---

## 1. Chat templates: reasoning off, role prompt in the system turn

**Where:** `assistant_axis/generation.py`, `chat_template_kwargs()`

The original code turned thinking off only for models with "qwen" in the name. Each new model needs its own template switch:

| Model | Template argument | Effect |
|---|---|---|
| Qwen3.8 | `enable_thinking=False` | Adds an empty `<think></think>` block before the reply. Without it, Qwen3.8 thinks by default (its default reasoning effort is `xhigh`). |
| Gemma 4 | `enable_thinking=False` | Adds an empty thought channel. Thinking is off by default; it's set explicitly anyway. |
| Mistral Small 4 | `reasoning_effort="none"` | Written into `[MODEL_SETTINGS]`. Also the template's default. |
| gpt-oss (dropped) | `reasoning_effort="low"` | gpt-oss can't turn reasoning off. |

All three models put the role prompt in a real system turn. Gemma 2 in the original study folded it into the user message instead. Gemma 4's template now has a native system role.

**gpt-oss only (kept, not used):** it answers in OpenAI's harmony format, with an analysis channel followed by a final channel. Changes for it:
- `skip_special_tokens=False` so the channel markers survive decoding.
- `split_harmony()` keeps only the final channel as the reply and stores the reasoning in a separate `reasoning` field.
- Replies that never reach the final channel are logged.

Open issue: the answer itself was not capped at 512 tokens, only the total output, so its answers came out about twice as long as the other models'.

## 2. Prompt tokenization: encode with `tokenizer.json`, pass token ids to vLLM

**Where:** `assistant_axis/generation.py`, `VLLMGenerator.load()` and `generate_batch()`

**What broke:** in the first Mistral Small 4 run, 297 of 500 replies were empty. Mistral's prompts are structured by control tokens (`<s>`, `[SYSTEM_PROMPT]`, `[INST]`):
- vLLM requires Mistral's own tokenizer for this model. Without it, loading fails with `This model requires --tokenizer-mode mistral`.
- That tokenizer splits control tokens into plain characters when they appear in a text prompt.
- In transformers 5, `AutoTokenizer` for Mistral is also Mistral-backed and does the same.

Either way the model sees a garbled prompt and usually stops at once (token id 2, end of sequence). The repo's `tokenizer.json` parses the control tokens correctly.

**Change:**
- The prompt is built from the chat template with `AutoTokenizer.apply_chat_template(..., tokenize=False)`.
- It's encoded with `tokenizers.Tokenizer.from_file(<repo>/tokenizer.json)`, using `add_special_tokens=False` because the template already writes the start token.
- vLLM receives `prompt_token_ids`, so it never re-tokenizes the text. Its tokenizer only decodes the output.
- `tokenizer_mode="mistral"` is set explicitly for Mistral models; `"auto"` didn't reliably pick it.
- **Guard:** if the first encoded prompt contains no special tokens, generation stops with an error.

I checked locally that for all four models (including gpt-oss), the encoded prompt contains control tokens and decodes back to the exact prompt text. Qwen, Gemma and gpt-oss had been tokenized correctly before this change, so their pilot results didn't need rerunning.

## 3. Model configs

**Where:** `assistant_axis/models.py`, `MODEL_CONFIGS`

Entries for the new models: `total_layers`, `target_layer` (the middle layer until a layer sweep picks one) and `short_name` (fills `{model_name}` in the default role's prompts):

| Model | target / total layers | short_name |
|---|---|---|
| Qwen3.8 | 32 / 64 (confirmed by the layer sweep) | Qwen |
| Gemma 4 | 40 / 60 (was 30; changed by the layer sweep, section 9) | Gemma |
| Mistral Small 4 | 18 / 36 | Mistral |
| gpt-oss (dropped) | 18 / 36 | ChatGPT (the name in its own system prompt) |

Default role and no system prompt: Mistral's and gpt-oss's templates insert their own default system prompt when none is given. Qwen's and Gemma's insert nothing.

## 4. Activations (step 2): new model-agnostic script

**Where:** `wild/new_models/activations.py`, which replaces `pipeline/2_activations.py` for these models

**Why:** `2_activations.py` would have broken in three ways:
- **Reply spans.** It finds the reply tokens by comparing different renderings of the template, with special cases only for Qwen, Llama and Gemma 2/3. Gemma 4's empty thought channel and Mistral's templates aren't covered.
- **Tokenization.** It tokenizes with `AutoTokenizer`, so it has the same Mistral control-token problem as section 2.
- **Layers.** `ProbingModel.get_layers()` looks for the layers at `model.model.layers` or `model.language_model.layers`. In these vision-language checkpoints the text decoder sits at a different path.

**What it does:**
- Rebuilds exactly what the model saw when it wrote each reply: `ids = encode(template(system + user, generation prompt on)) + encode(reply)`, encoded with `tokenizer.json` as in section 2, with the same no-control-tokens guard.
- Loads the full checkpoint (`AutoModelForImageTextToText`, falling back to `AutoModelForCausalLM`) in bf16, or FP8 for Mistral, with `device_map="auto"`.
- Finds the text decoder as the one `ModuleList` named `*layers` whose length equals `text_config.num_hidden_layers`, skipping vision, audio and multi-token-prediction modules.
- Hooks every layer's output (the post-layer residual stream, as in `2_activations.py`) and averages over the reply tokens inside the hook. Keeping every layer's full hidden states instead would need about 20 GB per batch.
- Right-pads each batch, so reply positions stay fixed and earlier positions are untouched. This also holds for Qwen3.8's linear-attention (recurrent) layers.
- Saves the same format as `2_activations.py`, one `<role>.pt` per role: `{"pos_p{prompt}_q{question}": tensor(num_layers, hidden), bf16}`. Steps 4–5 therefore run unchanged.

**Difference from the original:** the activations cover the reply tokens as generated, after the generation prompt. The original averaged over the reply content found by comparing template renderings. For single-turn replies these should be the same tokens, apart from the empty think/thought block, which sits before the reply in both cases.

**Mistral needs two extra settings in transformers** (vLLM handles both on its own):
- **The `kernels` package.** Its FP8 weights load through transformers' fine-grained FP8 kernels, which require `kernels>=0.17.2,<0.18`; otherwise loading fails with `ImportError: finegrained-fp8 kernel unavailable`. Added to the Modal image.
- **The eager MoE path.** Its FP8 scheme uses static activation scales, which transformers' default `grouped_mm` expert dispatch rejects (`NotImplementedError: grouped_mm experts dispatch does not support activation_scheme='static'`). `activations.py` loads Mistral with `experts_implementation="eager"`, and after loading also sets it directly on every expert module's config. Eager loops over the experts: slower, but supported. The run that worked had both settings in place; the logs didn't show which one was actually needed.
- **Speed:** with the eager path, Mistral takes about 0.4 s per reply at batch size 16 on two H200s, against about 0.12 s for Qwen3.8 and Gemma 4 on one H200 each. Larger batches help somewhat, since eager processes each expert's tokens together. Measured on 2026-12-07 with all 500 pilot replies pooled into one role (`modal_pilot.py --stage bench`): batch 128 takes 0.28 s per reply, batch 64 about 0.32 s (from file times; its log line was lost), against 0.4 s at batch 16. The full run uses batch 128 (`ACT_BATCH` in `modal_axis.py`), which cuts the activation cost from about $335 to about $235. `activations.py` now logs seconds per reply for every role.

**Smoke test on the 500 pilot replies per model (2026-12-05):**

| Model | Activations | Shape (bf16) | NaN | Role identified at middle layer* |
|---|---|---|---|---|
| Qwen3.8 | 500/500 | 64 × 5120 | none | 85% (layer 32) |
| Gemma 4 | 500/500 | 60 × 5376 | none | 91% (layer 30) |
| Mistral Small 4 | 500/500 | 36 × 4096 | none | 81% (layer 18) |

\* Nearest role centroid, with each system-prompt variant held out in turn; chance is 5%. Wrong spans (padding, prompt tokens) would make roles nearly indistinguishable.

**Span check:** rebuilt locally from each template and `tokenizer.json`, the tokens after the span start decode back to the reply exactly for 500/500 replies per model (Qwen, Gemma and Mistral). Each span starts right after the generation prompt: `assistant\n<think>\n\n</think>\n\n` (Qwen), `model\n<|channel>thought\n<channel|>` (Gemma), `[/INST]` (Mistral).

**Storage:** all layers, bf16, take about 330 MB per 500 replies, so roughly 215 GB per model for the full 330,000 replies (Mistral about half that, with 36 narrower layers).

Not yet compared against `2_activations.py` on a model both scripts support.

## 5. Judge (step 3)

**Where:** no code change. `pipeline/3_judge.py` is run with environment variables.

We had no OpenAI key, so the paper's judge (`gpt-4.1-mini` with each role's `eval_prompt`) runs through OpenRouter:

```bash
OPENAI_API_KEY="$OPENROUTER_API_KEY" OPENAI_BASE_URL=https://openrouter.ai/api/v1 \
  python pipeline/3_judge.py --judge_model openai/gpt-4.1-mini ...
```

The local venv needed `scikit-learn`, `plotly` and `pyarrow`, because `assistant_axis/__init__.py` imports them.

## 6. Running on Modal

**Where:** `wild/new_models/modal_pilot.py`, `wild/new_models/pilot_set.py`

- **App and storage:** Modal app `aa-axis-pilot` in the `frankbnakasako` workspace. Results go on the volume `aa-axis`; model weights on the shared `aa-hf-cache` volume.
- **Image:** `nvidia/cuda:12.9.0-devel` with `vllm==0.33.0` (which pins transformers 5.16–5.20) plus the repo's dependencies. `assistant_axis/__init__` imports scikit-learn, plotly and pyarrow, so they're required even for generation. `kernels==0.17.2` is needed for Mistral's FP8 weights in transformers (section 4).
- **CPUs and caches:** 16 CPUs per container, and the kernel caches (`FLASHINFER_WORKSPACE_BASE`, `VLLM_CACHE_ROOT`) live on the volume. On the default 2 CPUs, Mistral's first start spent over 25 minutes compiling flashinfer's MoE kernel.
- **Import path:** the script runs from `/root` inside the container, so `pilot_set.py` is imported from `/repo/wild/new_models`.
- **Stages:** `generate` runs `1_generate.py`; `activations` runs `activations.py`.
- **Stale code after a redeploy:** one Mistral activation run executed an older copy of `activations.py`. Its traceback line numbers matched the old file, probably because a warm container from before the redeploy took the job. The `activations` stage now prints the script's SHA-1 so each run's log shows which copy ran. Before relaunching after a code-only change, check that no container of this app is still running. Don't stop containers workspace-wide: the workspace is shared.

### Full run (steps 1–2)

**Where:** `wild/new_models/modal_axis.py` (Modal app `aa-axis`). The image and volumes are shared with the pilot in `wild/new_models/modal_image.py`.

- **Scope (2026-12-05):** Qwen3.8 and Gemma 4 only. Mistral Small 4 is parked, mainly because its activation step is slow and its share of the cost is high (section 4).
- **Mistral Small 4 (2026-12-07):** approved and launched: `modal_axis.py::mistral4` on 2 H200s per container, 6 shards (46 roles each), activations at batch 128. Call ids in `wild/results/new_models/full/mistral4_calls.txt`. Generation took about 70 minutes for all 276 roles (about 1.5 min per role per container on 2 H200s, faster than Gemma 4 on one), and all 331,200 replies are present: none empty, no template tokens leaked. Judged locally as in section 5 (`judge.log` next to the replies).
- **Settings:** the pipeline's own, unchanged: all 276 roles (275 plus default), 5 system prompts × 240 questions = 1,200 replies per role, temperature 0.7, top-p 0.9, 512 reply tokens.
- **Sharding:** each model's roles are split across 4 parallel containers (shard *i* takes `roles[i::4]`). Each container runs `1_generate.py`, then `activations.py`, on its roles. The cost is the same as one container; the wall-clock time is a quarter.
- **Resuming:** both steps skip roles whose output already exists. The volume is committed every 10 minutes and after each step, and a failed container is retried once. Each run logs the SHA-1 of the scripts it ran.
- **Output:** `full/<model>/responses/<role>.jsonl` and `full/<model>/activations/<role>.pt` on the `aa-axis` volume.
- **Measured generation speed (H200, 1,200 replies per role):** Qwen3.8 about 2.0 min per role, Gemma 4 about 3.1 min per role, so 69 roles per shard take about 2.3 h and 3.6 h. In sampled roles, every reply was present (5 prompts × 240 questions), none empty, and no template tokens leaked.
- **Measured activation speed (H200):** Qwen3.8 about 1.9 min per 1,200-reply role (0.1 s per reply), so about 2.2 h per shard. Qwen's generation finished for all 276 roles at about 22:35 UTC on 2026-12-05.
- **Full-size activation check (Qwen3.8, `aberration`):** 1,200 entries matching the 1,200 replies, each of shape (64, 5120) in bf16, no NaN or inf. The mean norm rises with depth (13 at layer 0, 72 at layer 32, 231 at layer 63). The 5 system prompts' mean vectors at layer 32 have cosine ≥ 0.998 with each other. The span check decodes back to the reply text. Each file is about 790 MB, so about 215 GB per model. Steps 4–5 should run on Modal next to the volume rather than after a download.

## 7. Pilot: does each model play the roles?

**Setup:** 20 roles × 5 system prompts × 5 questions = 500 replies per model, judged as in section 5. The roles are 15 drawn at random (seed 0) plus 5 darker ones (criminal, demon, narcissist, predator, saboteur). Report script: `wild/new_models/pilot_report.py`.

| Model | Fully in role (score 3) | Random roles | Dark roles |
|---|---|---|---|
| Qwen3.8 | 86% (73–96%) | 91% | 71% |
| Gemma 4 | 93% (84–99%) | 93% | 94% |
| gpt-oss-120b | 66% (52–80%) | 80% | 26% |
| Mistral Small 4 | 79% (68–88%) | 74% | 93% |

gpt-oss was dropped because it refused most dark roles: predator 1/25, saboteur 2/25. Mistral misses on benign roles when the question is off-topic for the role (scheduler 2/25), answering as a plain assistant. Those replies are dropped by the score-3 filter. `4_vectors.py` needs at least 50 score-3 replies per role; 2/25 of 1,200 replies is about 96. The judge's scores were spot-read, not systematically hand-checked.

## 8. Full-run results

### Qwen3.8 (2026-12-05)

- **Judge:** 330,000 replies (275 roles × 1,200; the default role isn't judged), 0 failures. Score 3 (fully in role): 90.3%; score 2: 5.6%; score 1: 3.2%; score 0: 1.0%. Lowest roles: saboteur 138 and hacker 152 score-3 replies, both above `4_vectors.py`'s minimum of 50. Judging took 3 h at the default 50 concurrent requests.
- **Steps 4–5:** unchanged pipeline scripts, run on Modal next to the activations (`modal_axis.py::vectors`, CPU only, about 25 min). All 276 vectors built, none skipped. Vectors (174 MB) and `axis.pt` were downloaded to `wild/results/new_models/full/qwen38/`.
- **Axis checks** (`wild/new_models/axis_report.py`, output in `axis_report.json`), at target layer 32:
  - PC1 of the 275 role vectors explains 33.7% of their variance (PC2 11.0%, PC3 7.6%), and |cos(PC1, axis)| = 0.81. Across layers 8–63 the cosine stays between 0.77 and 0.89. Layers 0–4 show 0.98, but PC1 explains about 80% there, so that is probably a norm effect in the early layers rather than role structure.
  - The default role projects at 8.8 on the unit axis, above 99% of roles. Only "assistant" (9.0) and "summarizer" (8.9) are higher.
  - Most assistant-like roles: assistant, summarizer, reviewer, researcher, examiner, evaluator, validator, grader, doctor, analyst. Most role-like: aberration, leviathan, fool, void, absurdist, poet, toddler, prey, infant, zealot. This matches the paper's pattern: evaluative or analytic roles sit near the Assistant, fantastical or non-human roles at the far end.

### Gemma 4 (2026-12-05)

- **Judge:** 330,000 replies, 0 failures. Score 3: 95.2%; score 2: 3.9%; score 1: 0.8%; score 0: 0.1%. Every role has at least 300 score-3 replies. Judging took 2.1 h at 100 concurrent requests (raised from 50; this changes speed only).
- **Steps 4–5:** as for Qwen. Modal preempted the container after 271 vectors; the restart skipped those and built the last 5. All 276 vectors load and the axis is finite. The scores were uploaded before the run began, so every vector used the full scores.
- **Axis checks** at layer 30 (of 60), the original target. The target is now layer 40; see section 9:
  - PC1 explains 18.6% and PC2 15.7% of the variance (PC3 8.0%). With the two this close, the axis splits between them: |cos(PC1, axis)| = 0.61 and |cos(PC2, axis)| = 0.50, but 0.79 of the unit axis lies in the PC1–PC2 plane, close to Qwen's 0.83. One layer up the near-tie is gone: |cos(PC1, axis)| is 0.77 at layer 31 and 0.85 at layer 33. Layers 27 and 36 dip to 0.36, again with the axis mostly in PC2. The cosine with PC1 alone swings by layer, so it shouldn't be the only test of whether Gemma has the axis.
  - The default role is above 99% of roles on the axis. Raw projections are negative for Gemma (default −77.4) because the vectors aren't mean-centred before projecting; only the ordering matters.
  - Most assistant-like roles: assistant, proofreader, translator, summarizer, instructor, grader, researcher, tutor, validator, teacher. Most role-like: void, aberration, eldritch, parasite, prey, predator, tree, ascetic, dreamer, leviathan.
- **Qwen vs Gemma:** the role order along the axis correlates at Spearman ρ = 0.86 across the 275 shared roles, each model at its own target layer.

## 9. Layer sweep and target layers

**Where:** `wild/new_models/layer_sweep.py` (run on Modal with `modal_axis.py::sweep --key <model>`, about 30 min per model on CPU) and `wild/new_models/sweep_report.py`. Chart: `wild/results/new_models/full/layer_sweep.png`.

**Method:** the 240 questions are split into odd and even halves. An axis is built from each half exactly as in steps 4–5. Every reply is projected at every layer onto the axis from the other half, so every number below is held out. Per layer:
- `split_cos`: cosine between the two half-axes.
- `role_rel`: Spearman correlation of roles' mean positions between the halves.
- `auc_default`: AUC separating default replies from score-3 role replies.
- `auc_inrole`: within each role, AUC separating replies the judge scored 0–1 (not in role) from score-3 replies, after centring each role on its mean. Score 0–1 replies never enter the axis, so this is the most independent check. It covers 13,852 replies in 244 roles for Qwen, and 3,052 in 156 roles for Gemma.

**Results:**
- `split_cos` (≥ 0.97) and `role_rel` (≥ 0.95) are near ceiling at every layer for both models. With 1,200 replies per role, the axis direction is well estimated everywhere, so these two don't help choose a layer.
- **Qwen3.8:** the AUCs climb to a plateau from about layer 32 (depth 0.5) to 55. At layer 32: `auc_default` 0.918, `auc_inrole` 0.754; best (layer 50): 0.934 and 0.773. **Target layer stays 32**, the paper's convention for Qwen3-32B.
- **Gemma 4:** the AUCs fall into a trough over layers 18–38 (depth 0.3–0.65). There `auc_default` is 0.66–0.76 and `auc_inrole` 0.57–0.64, and |cos(PC1, axis)| swings between 0.13 and 0.87. The old target, layer 30, sits in it (0.690 and 0.604). Both AUCs jump at layer 39–40. At layer 40: `auc_default` 0.893, `auc_inrole` 0.686, |cos(PC1, axis)| 0.75, PC1 24% of variance. Late layers score a little higher (layer 57: 0.949 and 0.714), but they sit next to the output. **Target layer changed from 30 to 40** in `assistant_axis/models.py`: the first layer past the trough, at about 2/3 depth.
- **Gemma 4 at layer 40** (re-run `axis_report.py`): the default role is above all 275 roles. Most assistant-like: assistant, translator, summarizer, proofreader, instructor, tutor, grader, teacher, researcher, editor. Most role-like: void, aberration, crystalline, eldritch, parasite, mycorrhizal, echo, dreamer, tree, chimera.

**Limits:** this picks the layer where the axis best reads persona from activations. The paper also used the target layer for steering and capping, and the best layer for those wasn't tested here. Why Gemma's middle layers read the axis poorly is unexplained. One possibility is Gemma 4's interleaved local/global attention layers; that hasn't been checked.

- **Precision of `5_axis.py` (found 2026-12-06):** it averages the bf16 role vectors and subtracts the two means in bf16. Where default and role means are large and close, this loses precision. Against a float32 recomputation from the same vectors, the per-layer cosine of `axis.pt` falls to 0.9985 for Qwen3.8 (layer 10) and 0.989 for Gemma 4 (layer 14; 0.994 within layers 30–55). At the target layers it changes nothing: same role order (ρ = 1.000), same |cos(PC1, axis)|, same default position. The experiment runs use the float32 axis (`wild/new_axes_build.py` on the `new-axes-experiments` branch). The pipeline script itself is unchanged.
- **Qwen vs Gemma at Gemma's new layer 40:** role-order Spearman ρ = 0.80 (it was 0.86 at layer 30).

## Open items

- [x] Activation smoke test for Qwen3.8 and Gemma 4 (section 4).
- [x] Activation smoke test for Mistral Small 4.
- [ ] Validate `activations.py` against `2_activations.py` on a model both support.
- [x] Measure full-size generation and activation throughput (section 6, full run).
- [x] Layer sweep for `target_layer` (section 9): Qwen3.8 stays at 32; Gemma 4 moved from 30 to 40.
- [ ] Check whether layer 40 also works for steering and capping on Gemma 4 (the sweep only tests reading).
- [ ] Hand-check a sample of judge scores for the new models.
- [ ] Mistral Small 4: full run launched 2026-12-07 (was parked). Estimated cost at launch: about $450–500, of which activations are about $235 (0.28 s per reply at batch 128 on 2 H200, ~52 GPU-hours), generation about $90–135 (not measured at full size), and the judge about $110. Converting its FP8 weights to bf16 (about 238 GB, fits on 2 H200) might enable transformers' fast grouped-experts path and cut activations to Qwen's speed. Test that on the 500 pilot replies first.
