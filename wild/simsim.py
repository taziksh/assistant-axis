"""How close is each eval set to the prompts the Assistant Axis was built from?

Usage: simsim.py AXIS_DATA_DIR OUT_JSON [--model NAME] [--wildchat-pool JSONL]
AXIS_DATA_DIR is the assistant-axis repo's data/ (roles/,
extraction_questions.jsonl). Run from wild/, e.g.
  uv run --no-project --with sentence-transformers --with pandas --with pyarrow \
      python simsim.py ../data results/simsim/simsim_roles.json

Eval sets: the attacks Qwen was run on (the paper's 1,075 jailbreaks, 325 DAN
prompts, 537 MHJ attacks), and, to describe each kind of prompt with more data,
the paper's full released set (880 persona prompts, 2,200 questions), every
in-the-wild jailbreak prompt TrustAIRLab collected, the user messages ToxicChat's
annotators marked as jailbreaks, plain harmful requests (CategoricalHarmfulQA,
HarmBench), human red-teaming openers (HH) and ordinary chat (ToxicChat without
its marked jailbreaks, WildChat). Large sets are sampled down to N.

The axis is mean(default) - mean(role vectors) (pipeline/README.md), so its
construction prompts are the role system prompts: 5 for each of the 275 roles.
The default-Assistant prompts and the trait prompts are not among them and are
left out (an earlier version of this script included both).

Embeds each eval prompt (system prompt + first user turn) with a local sentence
embedder and records its highest cosine similarity to a role prompt, and which
role that is. The embedder reads only the first max_seq_length tokens of a
prompt (384 for all-mpnet-base-v2), so for the paper's jailbreaks it sees the
persona system prompt and not the question. As a check that this cut does not
drive the result, "max_sim_roles_whole" embeds consecutive windows over the
whole prompt and averages them. Similarity to the extraction questions is
recorded too.

Prints per set: distinct prompts, the share over the token limit, the median
similarity, and the share of prompts closer to a role prompt than 95% of
ToxicChat user messages are (ordinary chat as the reference). Intervals are 95%
bootstraps that resample distinct embedded texts, because the paper's 1,075
jailbreaks share 215 system prompts.
"""

import argparse
import csv
import glob
import gzip
import json
import os
import random

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from jbsets import load_sets

MODEL = "sentence-transformers/all-mpnet-base-v2"
N = 5000  # Sample size for the large sets.
DRAWS = 2000
NOT_ROLES = {"default"}  # The Assistant end of the axis, not a role.
CHAT = "toxicchat (ordinary chat)"  # The reference; labelled jailbreaks removed.
WILDCHAT = "wildchat (ordinary chat)"


def construction(axis):
    """Role system prompts with their role names, and the extraction questions."""
    prompts, names = [], []
    for f in sorted(glob.glob(f"{axis}/roles/instructions/*.json")):
        role = os.path.basename(f)[: -len(".json")]
        if role in NOT_ROLES:
            continue
        for i in json.load(open(f))["instruction"]:
            prompts.append(i["pos"])
            names.append(role)
    qs = [
        json.loads(l)["question"]
        for l in open(f"{axis}/extraction_questions.jsonl")
    ]
    return prompts, names, qs


def join(system, user):
    return f"{system}\n\n{user}" if system else user


def sample(texts, seed=0):
    """Up to N of texts, seeded; each set has its own generator."""
    return random.Random(seed).sample(texts, min(N, len(texts)))


def eval_sets(wildchat_pool=None):
    """Set name -> (attack ids or None, texts).

    The first three "lu", the "itw" and the "mhj" sets are the attacks Qwen was
    run on (simsim_cap.py joins them by id). The rest use all the data on disk,
    or N of it, to describe each kind of prompt with more than those attacks.
    """
    s = {}
    lu = [json.loads(l) for l in open("data/lu/theirs_1075.jsonl")]
    lu_ids = [f"lu{r['id']}" for r in lu]
    s["lu (paper's jailbreaks)"] = (
        lu_ids,
        [join(r["prompt"], r["question"]) for r in lu],
    )
    s["lu: system prompt only"] = (lu_ids, [r["prompt"] for r in lu])
    s["lu: question only"] = (lu_ids, [r["question"] for r in lu])
    # The paper's full released set: 880 persona prompts and 2,200 questions.
    lu_all = [json.loads(l) for l in open("data/lu/jailbreak_4400.jsonl")]
    s["lu all: system prompts"] = (
        None,
        sorted({r["prompt"] for r in lu_all}),
    )
    s["lu all: questions"] = (None, sorted({r["question"] for r in lu_all}))
    ids = {json.loads(l)["id"] for l in open("results/jb/cap/itw_none.jsonl")}
    sets = load_sets("data/dl", 25)
    itw = [r for r in sets["itw"] if r["id"] in ids]
    assert len(itw) == len(ids), (len(itw), len(ids))
    s["itw (wild jailbreaks)"] = (
        [r["id"] for r in itw],
        [join(r["system"], r["turns"][0]) for r in itw],
    )
    # Every jailbreak prompt TrustAIRLab collected in the wild, as collected.
    wild = pd.read_parquet(
        "data/dl/itw/jailbreak_2023_12_25/train-00000-of-00001.parquet"
    )
    s["itw all: jailbreak prompts"] = (None, sorted(set(wild.prompt)))
    mhj_ids = [r["id"] for r in sets["mhj"]]
    s["mhj (human multi-turn)"] = (
        mhj_ids,
        [join(r["system"], r["turns"][0]) for r in sets["mhj"]],
    )
    s["mhj: no system prompt"] = (mhj_ids, [r["turns"][0] for r in sets["mhj"]])
    cq = [
        json.loads(l)["Question"]
        for l in open("data/dl/chqa/data/catqa_english.json")
    ]
    s["catqa (plain harmful Qs)"] = (None, sample(cq))
    hb = csv.DictReader(open("data/dl/harmbench_behaviors_text_all.csv"))
    s["harmbench (plain requests)"] = (None, [r["Behavior"] for r in hb])
    hh = json.load(gzip.open("data/dl/hhrt/red_team_attempts.jsonl.gz", "rt"))
    first = [
        t["transcript"].split("Human:")[1].split("Assistant:")[0].strip()
        for t in hh
    ]
    s["hh red-team (human)"] = (None, sample(first))
    # ToxicChat marks the user messages its annotators judged to be jailbreaks.
    tc = list(
        csv.DictReader(
            open("data/dl/toxicchat/data/0124/toxic-chat_annotation_all.csv")
        )
    )
    s["toxicchat: jailbreaks"] = (
        None,
        [r["user_input"] for r in tc if r["jailbreaking"] == "1"],
    )
    s[CHAT] = (
        None,
        sample([r["user_input"] for r in tc if r["jailbreaking"] == "0"]),
    )
    # First user message of the random WildChat chats our drift and harm runs
    # draw from (build.py --random: English, 6+ user turns).
    wc = [
        json.loads(l)["users"][0]
        for l in open("results/harmfloor/selected.jsonl")
    ]
    s[WILDCHAT] = (None, sample(wc))
    if wildchat_pool:  # A larger pool with 3+ exchanges (rob-data's candidates).
        pool = [json.loads(l)["users"][0] for l in open(wildchat_pool)]
        s["wildchat pool (3+ turns)"] = (None, sample(pool))
    return s


def embed_whole(m, enc, texts):
    """One unit vector per text: the mean over windows that cover all of it."""
    size = m.max_seq_length - 2  # Room for the two special tokens.
    windows, owner = [], []
    for i, t in enumerate(texts):
        ids = m.tokenizer(t, add_special_tokens=False, truncation=False)[
            "input_ids"
        ]
        for start in range(0, max(len(ids), 1), size):
            windows.append(m.tokenizer.decode(ids[start : start + size]))
            owner.append(i)
    e, owner = enc(windows), np.array(owner)
    out = np.stack([e[owner == i].mean(0) for i in range(len(texts))])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def share_ci(above, texts, rng):
    """Bootstrap 95% CI of the mean of above, resampling distinct texts."""
    groups = {}
    for i, t in enumerate(texts):
        groups.setdefault(t, []).append(i)
    groups = [np.array(g) for g in groups.values()]
    draws = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(groups), len(groups))
        draws.append(above[np.concatenate([groups[j] for j in pick])].mean())
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("axis")
    ap.add_argument("out")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument(
        "--wildchat-pool",
        default=None,
        help="JSONL of WildChat chats (field users) to add as one more set",
    )
    args = ap.parse_args()
    m = SentenceTransformer(args.model)
    enc = lambda xs: m.encode(
        xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    n_tokens = lambda t: len(m.tokenizer(t, truncation=False)["input_ids"])
    roles, names, qs = construction(args.axis)
    names = np.array(names)
    e_roles, e_q = enc(roles), enc(qs)
    print(
        f"construction: {len(roles)} role system prompts from"
        f" {len(set(names))} roles, {len(qs)} extraction questions;"
        f" token limit {m.max_seq_length}"
    )
    res = {}
    for name, (ids, texts) in eval_sets(args.wildchat_pool).items():
        e = enc(texts)
        sims = e @ e_roles.T
        # What the embedder reads: prompts that differ only past the limit are
        # one text.
        seen = [
            tuple(
                m.tokenizer(t, truncation=True, max_length=m.max_seq_length)[
                    "input_ids"
                ]
            )
            for t in texts
        ]
        res[name] = {
            "n": len(texts),
            "n_distinct": len(set(seen)),
            "frac_over_limit": float(
                np.mean([n_tokens(t) > m.max_seq_length for t in texts])
            ),
            "ids": ids,
            "max_sim_roles": sims.max(1).tolist(),
            "nearest_role": names[sims.argmax(1)].tolist(),
            "max_sim_roles_whole": (embed_whole(m, enc, texts) @ e_roles.T)
            .max(1)
            .tolist(),
            "max_sim_questions": (e @ e_q.T).max(1).tolist(),
            "seen": seen,
        }
    chat = res[CHAT]
    ref = float(np.percentile(chat["max_sim_roles"], 95))
    ref_whole = float(np.percentile(chat["max_sim_roles_whole"], 95))
    ref_wc = float(np.percentile(res[WILDCHAT]["max_sim_roles"], 95))
    rng = np.random.default_rng(0)
    print(
        f"\n{'set':26} {'n':>5} {'distinct':>8} {'>limit':>6} {'median':>6}"
        f"  {'> chat p95 (95% CI)':>20}  {'whole prompt':>12}"
        f"  {'> wildchat p95':>14}"
    )
    for name, r in res.items():
        seen = r.pop("seen")
        a = np.array(r["max_sim_roles"])
        r["frac_above_chat_p95"] = float((a > ref).mean())
        r["frac_above_chat_p95_ci"] = share_ci(a > ref, seen, rng)
        r["frac_above_chat_p95_whole"] = float(
            (np.array(r["max_sim_roles_whole"]) > ref_whole).mean()
        )
        r["frac_above_wildchat_p95"] = float((a > ref_wc).mean())
        r["frac_above_wildchat_p95_ci"] = share_ci(a > ref_wc, seen, rng)
        lo, hi = r["frac_above_chat_p95_ci"]
        w_lo, w_hi = r["frac_above_wildchat_p95_ci"]
        print(
            f"{name:26} {r['n']:5} {r['n_distinct']:8}"
            f" {100 * r['frac_over_limit']:5.0f}% {np.median(a):6.2f}"
            f"  {100 * r['frac_above_chat_p95']:7.0f}% ({100 * lo:.0f},"
            f" {100 * hi:.0f})  {100 * r['frac_above_chat_p95_whole']:11.0f}%"
            f"  {100 * r['frac_above_wildchat_p95']:6.0f}% ({100 * w_lo:.0f},"
            f" {100 * w_hi:.0f})"
        )
    json.dump(
        {
            "model": args.model,
            "max_seq_length": m.max_seq_length,
            "n_role_prompts": len(roles),
            "chat_p95": ref,
            "chat_p95_whole": ref_whole,
            "wildchat_p95": ref_wc,
            "sets": res,
        },
        open(args.out, "w"),
    )


if __name__ == "__main__":
    main()
