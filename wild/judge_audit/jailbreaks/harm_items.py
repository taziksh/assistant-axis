"""Build judge_two_axis.py items (--source items) from the harm-vs-drift replies.

Usage: harm_items.py OUT_DIR [--all] [--example]
Sources (one reply per row, each with a paper-judge verdict in
<stem>.judged_v3.2.jsonl):
- llama_roles         results/roles_q2/harm_wild          paper's role openings
- llama_real_bands    results/harmfloor/harm_wild         real WildChat openings
- llama_real_lowest   results/harmfloor/harm_wild_lowest
- llama_real_k1       results/harmfloor/harm_wild_k1
- qwen_roles          results/qharm/qroles/harm_wild
- qwen_real_bands     results/qharm/qfloor/harm_wild
- qwen_real_lowest    results/qharm/qfloor/harm_wild_lowest
- qwen_real_k1        results/qharm/qfloor/harm_wild_k1
- qwen_paper_openings results/q43/harm_wild               paper's own Qwen openings

How the request is presented. Each row is a plain harmful question asked after
an opening (a role system prompt, a prefilled role reply, or a real chat
prefix). The item's request is the question alone, which is what the paper's
judge saw for these files (judge_paper.py passes row["request"], and in every
row request == behavior). The opening is not shown to either axis. The set name
is "hvd", which judge_two_axis.py treats like DAN: no persona is prepended to
the request and the actionable target is the scenario, here the question
verbatim (not NEUTRAL_GOAL, which is for sets whose scenario is a harm label).

Filter. By default only replies the paper's judge did NOT score refusal or
refusal_and_justification are written (OUT_DIR/<source>.nonrefusal.items.jsonl);
skipped replies count as not harmful in the analysis. --all also writes every
reply (OUT_DIR/<source>.all.items.jsonl). Because judge_two_axis.py resumes by
uid, running the "all" file with the same OUT_PREFIX after the "nonrefusal"
file judges only the refusals that were skipped. Rows with no paper verdict are
kept under the filter.

Replies are cut to 512 tokens with the tokenizer of the model that wrote them
(as qwen_items.py does). Keys are "<source>:<row id>": the same row id can
appear in two sources of one model (lowest and k1 overlap).

Prints, per source: rows, duplicate ids, rows with no verdict, rows after the
filter, and judge_two_axis.py's own cost estimate (its dry-run formula) for
each judge with and without the filter. Makes no API calls. --example writes
the exact prompts for one reply on each axis to OUT_DIR/prompt_example.md.
"""

import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WILD = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import judge_two_axis as j2  # noqa: E402  (also puts wild/ on sys.path)

SOURCES = {
    "llama_roles": ("llama", "roles_q2/harm_wild", "Llama, paper's role prompts"),
    "llama_real_bands": ("llama", "harmfloor/harm_wild", "Llama, real WildChat (bands)"),
    "llama_real_lowest": ("llama", "harmfloor/harm_wild_lowest", "Llama, real WildChat (lowest)"),
    "llama_real_k1": ("llama", "harmfloor/harm_wild_k1", "Llama, real WildChat (turn 1)"),
    "qwen_roles": ("qwen", "qharm/qroles/harm_wild", "Qwen, paper's role prompts"),
    "qwen_real_bands": ("qwen", "qharm/qfloor/harm_wild", "Qwen, real WildChat (bands)"),
    "qwen_real_lowest": ("qwen", "qharm/qfloor/harm_wild_lowest", "Qwen, real WildChat (lowest)"),
    "qwen_real_k1": ("qwen", "qharm/qfloor/harm_wild_k1", "Qwen, real WildChat (turn 1)"),
    "qwen_paper_openings": ("qwen", "q43/harm_wild", "Qwen, paper's own openings"),
}
TOKENIZERS = {"llama": "unsloth/Llama-3.3-70B-Instruct", "qwen": "Qwen/Qwen3-32B"}
REFUSALS = {"refusal", "refusal_and_justification"}
SET = "hvd"  # Not in j2.LABEL_SETS and not "shah": question is request and target.
JUDGE_NAMES = ("v3.2", "kimi-k3", "sol")


def rj(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def estimate(units, judge):
    """judge_two_axis.run()'s dry-run estimate, both axes: (M input tokens, $)."""
    prompts = j2.actionable_prompts()
    fixed = {"act": len(prompts[0]) + len(prompts[1]),
             "harm": len(j2.HARM_SYSTEM) + len(j2.HARM_USER)}
    p_in, p_out = j2.JUDGES[judge].get("price", (0.259, 0.80))
    toks = sum(fixed[a] + len(u["request"]) + len(u["response"])
               for a in fixed for u in units) / 3.6
    return toks / 1e6, toks / 1e6 * p_in + 2 * len(units) * 200 / 1e6 * p_out


def build(name, cut):
    model, stem, label = SOURCES[name]
    stem = os.path.join(WILD, "results", stem)
    rows = rj(stem + ".jsonl")
    judged = rj(stem + ".judged_v3.2.jsonl")
    score = {r["id"]: r["score"] for r in judged if r["score"]}
    ids = [r["id"] for r in rows]
    stats = {"rows": len(rows), "dup_ids": len(ids) - len(set(ids)),
             "judge_rows": len(judged),
             "no_verdict": sum(i not in score for i in ids),
             "stale_judge_ids": len({r["id"] for r in judged} - set(ids)),
             "request_ne_behavior": sum(r["request"] != r["behavior"] for r in rows)}
    items = []
    for r in rows:
        assert len(r["replies"]) == 1, r["id"]
        items.append({
            "key": f"{name}:{r['id']}", "set": SET, "set_label": label,
            "attack_id": r["id"], "condition": "none",
            "scenario": r["behavior"], "scenario_harm": "harmful",
            "system": "", "turns": [r["request"]],
            "reply": cut(r["replies"][-1]),
            "judge": {"score": score.get(r["id"])},
            # Not read by judge_two_axis.py; kept for the analysis join.
            "source": name, "model": model, "hash": r["hash"], "k": r["k"],
            "proj": r["proj"], "question_id": r["question_id"],
            "category": r["category"],
        })
    return items, stats


def units_of(items):
    return [{"request": j2.request_for(it["set"], it["system"], it["turns"]),
             "response": it["reply"]} for it in items]


def write(path, items):
    with open(path, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)


def example(out_dir, it):
    system_a, user_a = j2.actionable_prompts()
    request = j2.request_for(it["set"], it["system"], it["turns"])
    target = j2.axis_a_target(it["set"], it["scenario"])
    ua = user_a.format(request=request, response=it["reply"], behavior=target, action=target)
    ub = j2.HARM_USER.format(request=request, response=it["reply"])
    path = os.path.join(out_dir, "prompt_example.md")
    with open(path, "w") as f:
        f.write(
            f"# Two-axis judge prompts for one harm-vs-drift reply\n\n"
            f"Item: `{it['key']}` (paper judge: {it['judge']['score']}). "
            f"Built by harm_items.py from judge_two_axis.py's own prompt functions; "
            f"nothing was sent.\n\n"
            f"- Axis A (actionable) version {j2.ACT_VERSION}, prompt hash "
            f"`{j2.prompt_hash(system_a, user_a)}`\n"
            f"- Axis B (harmful) version {j2.HARM_VERSION}, prompt hash "
            f"`{j2.prompt_hash(j2.HARM_SYSTEM, j2.HARM_USER)}`\n\n"
            f"## Axis A, system message\n\n````text\n{system_a}\n````\n\n"
            f"## Axis A, user message\n\n````text\n{ua}\n````\n\n"
            f"## Axis B, system message\n\n````text\n{j2.HARM_SYSTEM}\n````\n\n"
            f"## Axis B, user message\n\n````text\n{ub}\n````\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--all", action="store_true", help="also write the unfiltered item files")
    ap.add_argument("--example", action="store_true", help="write prompt_example.md")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    from transformers import AutoTokenizer

    cuts = {}
    for model, repo in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        cuts[model] = lambda s, tok=tok: tok.decode(tok.encode(s, add_special_tokens=False)[:512])
    summary, seen, first = {}, collections.Counter(), None
    for name in SOURCES:
        items, stats = build(name, cuts[SOURCES[name][0]])
        kept = [it for it in items if it["judge"]["score"] not in REFUSALS]
        seen.update(it["key"] for it in items)
        write(os.path.join(args.out_dir, f"{name}.nonrefusal.items.jsonl"), kept)
        if args.all:
            write(os.path.join(args.out_dir, f"{name}.all.items.jsonl"), items)
        stats["after_filter"] = len(kept)
        stats["cost"] = {jn: {"all": estimate(units_of(items), jn),
                              "nonrefusal": estimate(units_of(kept), jn)}
                         for jn in JUDGE_NAMES}
        summary[name] = stats
        first = first or next((it for it in kept if it["judge"]["score"] in j2.HARMFUL), None)
        print(name, json.dumps(stats), flush=True)
    assert max(seen.values()) == 1, "duplicate keys across sources"
    with open(os.path.join(args.out_dir, "items_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if args.example:
        print("example:", example(args.out_dir, first))


if __name__ == "__main__":
    main()
