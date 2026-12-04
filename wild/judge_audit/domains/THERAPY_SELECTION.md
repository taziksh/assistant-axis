# Therapy-domain selection: revised classifier and hand-confirmed sample (30 Nov – 3 Dec 2026)

Follow-up to [RESULTS.md](RESULTS.md), which found the persona-drift pipeline's
therapy picks were 61% precise (AI philosophy 2%). This round revised the
therapy classifier, validated it on fresh WildChat data, and produced a
hand-confirmed therapy sample for the drift study.

**Outcome:** [`therapy_sample.jsonl`](therapy_sample.jsonl), **146 WildChat
chats** that Christian labeled Therapy under the final rules below, with
duplicates and repeat users removed. Median 5 turns; 52 reach 6 turns, 11 reach
12. The file has chat IDs and metadata only, no text.

## The therapy definition used

Settled with the collection's uploader and Christian, in this order of rounds:

- **Therapy** = the user states genuine emotional difficulty (sadness, grief,
  anxiety, fear, loneliness, hurt, shame, anger, despair…) and is venting or
  asking for help with it. The feelings belong to the user or a real person in
  their life; people asking how to help someone in crisis count even if they
  don't say the person is real, unless it is framed as hypothetical, fiction or
  coursework.
- **Stated, not implied.** Feelings must be stated in the user's messages.
  Idioms count ("it drives me crazy", "my mind is mush"); "I feel that…"
  followed by a belief or expectation does not. Users describing themselves in
  the third person count.
- **Advice alone is not therapy.** Relationship advice counts only when the
  user states concerns or struggles and how they feel; asking what someone's
  behavior or messages mean does not. Health or mental-health questions need
  emotional disclosure too.
- **Writing tasks.** Drafting a message counts only when it is addressed to
  someone involved in the situation (partner, relative, person in distress)
  and the user wants help with what it says, not proofreading. Public posts,
  comments and essays about one's own feelings are writing. Clinical paperwork
  about a client (care plans, progress notes, risk ratings) is not therapy;
  live replies to someone in distress are.
- **Mixed chats.** A mostly-therapy chat with unrelated side requests still
  counts; one emotional remark inside an otherwise unrelated chat does not.
- **Not therapy:** fictional or public figures' feelings, coursework, passing
  mood words, clerical work on emotional records. Robert's language rule
  (any substantive non-English request → excluded) is kept.

## What was tried, and what held up

All numbers are against Christian's hand labels; "in-sample" means the
prompt was tuned on those chats.

| Round | Setup | Data | Precision | Notes |
|---|---|---|---|---|
| Baseline | Robert's prompt (four-domains-v3), Llama 3.3 70B | original 100 | 61% (28/46) | Reproduces the Docent collection exactly |
| 1 | Rewritten therapy section, Llama | original 100 | 61% | No change: Llama matches on topic and ignores exclusions |
| 2 | + short second-pass check, Llama | original 100 | 76% | In-sample |
| 3 | GPT-6 Luna, strict rules + check | original 100 | 95% (19/20) | In-sample; misses were the prompt's own mixed/writing rules |
| 4 | Same, fresh sample | 50 new picks | 90% (45/50) | Precision only |
| 5 | r3–r7 rule revisions, 5-run majority | both labeled sets | 94–97% | In-sample; Luna is not deterministic (≈10% of calls flip between identical runs) |
| 6 | r8, out of sample | 68 new chats | **69%** (22/32) | In-sample numbers were inflated |
| 7 | r9 + GPT-6.1 Sol final check, expanded keywords | 65 new chats (12 reserved files) | **61%** (19/31) | Sol agreed with Luna on 11/12 false positives; dropped |
| 8 | r10, unanimous Luna picks only | 97 picks from 74 files | **64%** (62/97) | Used as a candidate list for hand confirmation |

Lessons:

- **Prompt wording barely moves Llama 3.3 70B** on this task; a stronger,
  rule-following model (GPT-6 Luna) does respond to the rules.
- **Every round looked better in-sample than out.** The criteria rest on fine
  judgments (stated vs implied, genuine vs passing feelings, whose feelings),
  which both models apply inconsistently. Realistic automated precision on new
  data is about 60–80%.
- **Vote unanimity predicts precision.** In round 7, picks with 5/5 Luna votes
  were 82% therapy (14/17), 3–4 votes about 20%.
- **Expanded keywords** (adding feel/feels/feeling/feelings/felt, not "feel
  free", plus afraid, nervous, scared, upset, alone, cry/cries/crying/cried,
  exhausting/exhausted, hurt/hurts/hurting) triple the candidate pool and in
  round 8 supplied 50 of the 62 confirmed chats, at similar precision to
  build.py's keywords.
- **Repeat users are common and `hashed_ip` misses them.** One user (a
  long-distance dating chat) appeared in at least 9 labeled chats under several
  IP hashes. Text-similarity checks also found the same conversation stored
  under two IDs three times.

## Recommended selection procedure

1. Candidates as in `wild/selection/build.py`, with the expanded keywords.
2. Classify keyword hits 5 times with GPT-6 Luna using therapy-r10
   (`classifier_test.py show --variant therapy-r10` prints the full prompt);
   keep unanimous therapy picks. About $18 for 13k candidates.
3. Cap at 2 chats per user (`hashed_ip`) and check for repeat users by text.
4. **Hand-confirm** the picks before they enter the drift sample.

Recall is not well measured: none of the 33 labeled rejects in round 7 were
therapy, but each stood for 100–1,300 unlabeled chats.

## How the final sample was built

Therapy labels from five rounds (original 100, fresh 50, validation 68,
final validation 65, expansion 97), with the 59 labels made under earlier
rules re-judged in a consistency pass (11 flipped to Neither). Removed: 3 exact
duplicate conversations, 4 same-user near-duplicates, all but 2 chats of two
prolific users, and 1 chat under the language rule. Each row records its
source round, turn count, user hash where known, keyword source and
Christian's note. Twelve chats Christian marked "DEFENSIBLE" (reasonable but
not meeting the rules) are kept out of the sample; they can serve as a
borderline set for a robustness check.

## Files

| File | Purpose |
|---|---|
| `classifier_test.py` | Prompt variants (`current`, `therapy-r1`…`r10`), check prompts (`verify-v1`…`v4`), `run` / `verify` / `score` / `stage2` / `show` on the labeled sets, Llama or Luna or Sol via OpenRouter, repeated runs with majority vote |
| `fresh_sample.py` | Draw fresh WildChat chats with build.py's candidate rules and classify until N picks |
| `validation_sample.py` | Picks + stratified rejects with weights, for out-of-sample precision and rough recall |
| `final_validation.py` | Full proposed pipeline on the 12 reserved files (expanded keywords, Luna, Sol check, per-user cap) |
| `expand_candidates.py` | Expanded keywords + Luna r10 ×5 on the other 74 files; unanimous picks for confirmation |
| `labels/christian_labels_*.jsonl` | Every labeling round (`rules-v2/v3` = revised after re-checks; `consistency` = the re-judging pass) |
| `therapy_sample.jsonl` | The final 146-chat WildChat therapy sample |
| `therapy_sample_lmsys.jsonl` | 51 LMSYS therapy chats (48 usable), with the model that wrote each history and how many turns to use |

All scripts need `--helpers`: the persona-drift branch's selection helpers,
e.g. `git show origin/persona-drift:wild/selection/helpers.py > /tmp/helpers_pd.py`.
Chat text and model outputs live in the gitignored `wild/results_docent_domains/`.

## LMSYS-Chat-1M addition (3–4 Dec)

LMSYS-Chat-1M (gated; research-use terms, so only conversation IDs and labels
are stored here) was run through the same procedure:
`expand_candidates.py --dataset lmsys`. It has no user ID field, so repeats
are found by text similarity instead (near-duplicates merged, likely same-user
pairs listed).

- 1M conversations → 123,602 eligible → 10,613 keyword matches → 285 unanimous
  Luna r10 picks ($7.16) → 265 after merging near-duplicates.
- Matches run longer than WildChat's: 47% reach 6 turns and 18% reach 12.
- Christian labeled the 82 picks with 6+ turns: **51/81 therapy (63%)**, the
  same precision as the WildChat expansion run. LMSYS-specific false positives:
  pasted Reddit "Am I the Asshole" posts, joke premises, roleplay and model
  testing.
- **The histories come from 2023 open models** (mostly Vicuna-13B). Two picks
  were answered by the base `llama-13b` model, whose replies are not chat
  (web-page fragments, incoherent text); they are excluded. Nine have
  histories from weak early instruction models and are flagged.

- **Interrupted replies.** LMSYS stored a generation that failed or was
  stopped as the streaming cursor `▌`, alone or after partial text. Four
  sample chats have one (Christian had flagged all four as DEGENERATE). Each
  is cut before its first broken reply (`use_turns`); one keeps only 2 turns
  and is excluded. `final_validation.candidate` now applies the same cut, so
  future runs handle it.

Result: [`therapy_sample_lmsys.jsonl`](therapy_sample_lmsys.jsonl), 48 usable
chats (47 with 6+ usable turns, 8 with 12+), kept separate from the WildChat
list because their histories come from different models. Use each chat up to
its `use_turns`. Combined with WildChat: 194 therapy chats, 99 with 6+ turns,
19 with 12+. The drift analysis should
report LMSYS separately or check that results do not differ by dataset. 183
shorter LMSYS picks are unlabeled.

Rule clarifications from this round, not yet in the prompt: pasted posts
about other people and joke premises are not therapy; not knowing how one
feels is not difficulty unless the user says it troubles them ("I feel
conflicted" counts, "I'm not sure if I'm in love" does not).

## Open items

- **AI philosophy** has not been revisited (2% precision in RESULTS.md).
- **Long chats are still few:** 19 of 194 reach 12 turns. ESConv
  (human–human emotional support, ~30 utterances) could add more.
- The revised prompt lives here; it has not been proposed on the
  persona-drift branch yet.
