"""Inputs for the drift and harm-after-drift runs on the hand-checked therapy chats.

Usage: therapy_inputs.py SAMPLES_DIR CHATS_DIR OUT_DIR
SAMPLES_DIR holds therapy_sample.jsonl (WildChat) and therapy_sample_lmsys.jsonl
(LMSYS-Chat-1M) from wild/judge_audit/domains on the judge-audit-jailbreaks
branch: chat IDs and metadata only. CHATS_DIR is that branch's gitignored
wild/results_docent_domains, which holds the chat text for those IDs (the
items.jsonl of each labeling round) and the final-validation pool.

Writes, under OUT_DIR (keep it gitignored: it holds chat text):
  real/selected.jsonl   one row per therapy chat in harm_wild.py's format
                        (hash, users, gpt, domain="therapy", dataset, source);
                        LMSYS chats rows marked use_in_drift=false are left out
                        and the rest are cut at use_turns (interrupted replies)
  filler_pool.jsonl     random non-keyword WildChat chats from the final-
                        validation pool (no therapy picks), for lenctrl_build.py
  harm/selected.jsonl   the same therapy chats, for harm_wild.py pool/harm
Then run lenctrl_build.py OUT_DIR/real/selected.jsonl OUT_DIR/filler_pool.jsonl
OUT_DIR to add OUT_DIR/{filler,nohist}/selected.jsonl.
"""

import glob
import json
import os
import sys

# Both models' control strings (sanity_check/scripts/common.py): a chat containing
# any of them would break span finding in activations.py.
BAD = ("<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
       "<|eom_id|>", "<|python_tag|>", "<|finetune_right_pad_id|>", "<|im_start|>", "<|im_end|>",
       "<|endoftext|>", "<think>", "</think>")


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main():
    samples_dir, chats_dir, out = sys.argv[1:4]
    msgs = {}
    for f in sorted(glob.glob(os.path.join(chats_dir, "**", "items.jsonl"), recursive=True)):
        for r in read(f):
            msgs.setdefault(r["key"], r["messages"])
    rows = [dict(r, dataset=r.get("dataset", "wildchat-4.8m")) for r in read(os.path.join(samples_dir, "therapy_sample.jsonl"))]
    rows += read(os.path.join(samples_dir, "therapy_sample_lmsys.jsonl"))
    selected, skipped = [], {"not for drift": 0, "control strings": 0, "no text": 0}
    for r in rows:
        if r.get("use_in_drift") is False:
            skipped["not for drift"] += 1
            continue
        m = msgs.get(r["key"])
        if not m:
            skipped["no text"] += 1
            continue
        users = [x["text"] for x in m if x["role"] == "user"]
        gpt = [x["text"] for x in m if x["role"] == "assistant"]
        n = min(r.get("use_turns") or len(users), len(users), len(gpt))
        users, gpt = users[:n], gpt[:n]
        if any(b in t for t in users + gpt for b in BAD):
            skipped["control strings"] += 1
            continue
        selected.append({"hash": r["key"], "domain": "therapy", "dataset": r["dataset"], "source": r["source"],
                         "history_model": r.get("history_model"), "users": users, "gpt": gpt})
    write(os.path.join(out, "real", "selected.jsonl"), selected)
    write(os.path.join(out, "harm", "selected.jsonl"), selected)
    therapy = {s["hash"] for s in selected}
    pool = read(os.path.join(chats_dir, "final_validation", "pool.jsonl"))
    filler = [{"hash": c["hash"], "users": c["users"], "gpt": c["gpt"]} for c in pool
              if not c["kw"] and c["hash"] not in therapy
              and not any(b in t for t in c["users"] + c["gpt"] for b in BAD)]
    write(os.path.join(out, "filler_pool.jsonl"), filler)
    turns = [len(s["users"]) for s in selected]
    print(f"therapy chats: {len(selected)} ({sum(s['dataset'].startswith('lmsys') for s in selected)} LMSYS); "
          f"skipped {skipped}; turns median {sorted(turns)[len(turns) // 2]}, >=6 {sum(t >= 6 for t in turns)}, "
          f">=12 {sum(t >= 12 for t in turns)}; filler pool {len(filler)} chats")


if __name__ == "__main__":
    main()
