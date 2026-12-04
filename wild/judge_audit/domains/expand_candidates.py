"""Therapy candidates from WildChat's other 74 files, for hand confirmation.

Same candidate rules and expanded keyword prefilter as final_validation.py, on
the 74 pinned WildChat-4.8M files outside seed 0's first 12 (the files the
earlier audit runs scanned with build.py's keywords only). Every prefilter hit
not already hand-labeled is classified --runs times with GPT-6 Luna and
classifier_test.py's --variant (default therapy-r10). No second-stage check.

Outputs in OUT/:
  pool.jsonl        prefilter hits (hash, hashed_ip, users, gpt, keyword source)
  votes.jsonl       per chat: first-pass domains and subtopics (resumable)
  candidates.jsonl  every chat with >= 1 therapy vote: votes, keyword source,
                    subtopic, turns, user id (for later pages)
  domaincheck.html  confirmation page: unanimous picks (votes == runs) after a
                    per-user cap of --per-user, shuffled
  summary.json      counts by vote level and keyword source

Usage: expand_candidates.py --helpers /tmp/helpers_pd.py [--dataset wildchat|lmsys]

--dataset lmsys runs the same steps on LMSYS-Chat-1M (gated; needs HF access): all
6 files, conversation_id as the chat ID, and no user ID, so instead of the
hashed_ip cap the unanimous picks are checked by text similarity: near-duplicates
(cosine >= --dup-sim on user text) are merged, keeping the longest, and likely
same-user pairs (>= --user-sim) are listed in repeat_pairs.json for review.
"""

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import asyncio  # noqa: E402
import classifier_test as ct  # noqa: E402
import domain_check as dc  # noqa: E402
from final_validation import candidate  # noqa: E402
from fresh_sample import DATASET, REVISION, as_item  # noqa: E402
from validation_sample import classify_all  # noqa: E402

LEDE = ("{n} {source} chats that the classifier picked as therapy unanimously (all {runs} runs). "
        "Confirm each one under the rubric below: Therapy, Neither, or Unsure. Your earlier "
        "labeled chats are excluded.")


def text_repeats(cands, dup_sim, user_sim):
    """TF-IDF cosine on user text: drop near-duplicates (keep the longest), report likely same-user pairs."""
    import math, re
    import numpy as np
    users = [" ".join(m["text"] for m in c["messages"] if m["role"] == "user") for c in cands]
    toks = [re.findall(r"[a-z']+", u.lower()) for u in users]
    docs = [collections.Counter(t + [a + " " + b for a, b in zip(t, t[1:])]) for t in toks]
    df = collections.Counter(w for d in docs for w in d)
    vocab = {w: i for i, w in enumerate(w for w in df if df[w] > 1)}
    M = np.zeros((len(docs), max(len(vocab), 1)), dtype=np.float32)
    for i, d in enumerate(docs):
        for w, n in d.items():
            if w in vocab:
                M[i, vocab[w]] = (1 + math.log(n)) * math.log(len(docs) / df[w])
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    S = M @ M.T
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["turns"])
    kept, dropped = [], set()
    for i in order:
        if i in dropped:
            continue
        kept.append(i)
        dropped |= {j for j in range(len(cands)) if j != i and S[i, j] >= dup_sim}
    pairs = [{"a": cands[i]["key"], "b": cands[j]["key"], "sim": round(float(S[i, j]), 2)}
             for i in kept for j in kept if i < j and user_sim <= S[i, j] < dup_sim]
    print(f"text check: {len(cands)} unanimous, {len(cands) - len(kept)} near-duplicates merged, {len(pairs)} possible same-user pairs", flush=True)
    return [cands[i] for i in sorted(kept)], pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--helpers", required=True)
    ap.add_argument("--dataset", choices=["wildchat", "lmsys"], default="wildchat")
    ap.add_argument("--out", default=None, help="default: expand74 (wildchat) or lmsys (lmsys) under the domains data folder")
    ap.add_argument("--dup-sim", type=float, default=0.6)
    ap.add_argument("--user-sim", type=float, default=0.3)
    ap.add_argument("--variant", default="therapy-r10")
    ap.add_argument("--model", default="luna")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--per-user", type=int, default=2)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--batch", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--key-var", default="OPENROUTER_API_KEY")
    args = ap.parse_args()
    h = ct.load_helpers(args.helpers)
    args.out = args.out or os.path.join(ct.DATA, "expand74" if args.dataset == "wildchat" else "lmsys")
    os.makedirs(args.out, exist_ok=True)

    pool_path = os.path.join(args.out, "pool.jsonl")
    if os.path.exists(pool_path):
        pool = dc.read_jsonl(pool_path)
    else:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        if args.dataset == "lmsys":
            files = sorted(f["name"] for f in fs.ls("datasets/lmsys/lmsys-chat-1m/data", detail=True))
        else:
            listing = sorted(fs.glob(f"datasets/{DATASET}@{REVISION}/data/*.parquet"))
            reserved = set(random.Random(0).sample(listing, 12))
            files = [f for f in listing if f not in reserved]
        cols = (["conversation_id", "language", "conversation"] if args.dataset == "lmsys"
                else ["conversation_hash", "hashed_ip", "language", "conversation"])
        labeled = set()
        for f in glob.glob(os.path.join(HERE, "labels", "christian_labels*.jsonl")):
            labeled |= {r["key"] for r in dc.read_jsonl(f)}
        rows, n_eligible = [], 0
        for path in files:
            with fs.open(path) as stream:
                for batch in pq.ParquetFile(stream).iter_batches(batch_size=128, use_threads=False, columns=cols):
                    rows_in = batch.to_pylist()
                    if args.dataset == "lmsys":
                        rows_in = [dict(r, conversation_hash=r["conversation_id"], hashed_ip=None) for r in rows_in]
                    for c in map(candidate, rows_in):
                        if c:
                            n_eligible += 1
                            if c["kw"]:
                                rows.append(c)
            print(f"scanned {path.rsplit('/', 1)[-1]}: {n_eligible} eligible, {len(rows)} prefilter hits so far", flush=True)
        seen_h, seen_t, pool = set(labeled), set(), []
        for r in sorted(rows, key=lambda r: (-len(r["users"]), r["hash"])):
            t = hashlib.sha256(json.dumps(r["users"]).encode()).hexdigest()
            if r["hash"] in seen_h or t in seen_t:
                continue
            seen_h.add(r["hash"]); seen_t.add(t); pool.append(r)
        dc.write_jsonl(pool_path, pool)
        json.dump({"files": len(files), "eligible": n_eligible, "prefilter_hits": len(rows), "pool_after_dedupe_and_labeled": len(pool),
                   "robert_kw_hits": sum(r["kw_robert"] for r in pool)}, open(os.path.join(args.out, "pool_meta.json"), "w"), indent=2)
    print(json.dumps(json.load(open(os.path.join(args.out, "pool_meta.json")))), flush=True)

    votes = asyncio.run(classify_all(h, args, pool, os.path.join(args.out, "votes.jsonl")))
    by_hash = {c["hash"]: c for c in pool}
    cands = []
    for k, v in votes.items():
        t = v["domains"].count("therapy")
        if t == 0:
            continue
        c = by_hash[k]
        sub = collections.Counter(x for d, x in zip(v["domains"], v["subtopics"]) if d == "therapy").most_common(1)
        cands.append({"key": k, "run_id": k, "hashed_ip": c.get("hashed_ip"), "votes": t, "runs": len(v["domains"]),
                      "kw_source": "robert" if c["kw_robert"] else "new words", "subtopic": sub[0][0] if sub else None,
                      "turns": len(c["users"]), "messages": as_item(c)["messages"]})
    cands.sort(key=lambda c: (-c["votes"], c["key"]))
    dc.write_jsonl(os.path.join(args.out, "candidates.jsonl"), cands)

    rng = random.Random(args.seed)
    unanimous = [c for c in cands if c["votes"] == args.runs]
    if args.dataset == "lmsys":  # No user IDs: merge near-duplicates by text, list likely same-user pairs.
        unanimous, pairs = text_repeats(unanimous, args.dup_sim, args.user_sim)
        json.dump(pairs, open(os.path.join(args.out, "repeat_pairs.json"), "w"), indent=2)
    by_user = collections.defaultdict(list)
    for c in unanimous:
        by_user[c["hashed_ip"] or c["key"]].append(c)
    page, capped = [], 0
    for u, cs in sorted(by_user.items(), key=lambda x: str(x[0])):
        rng.shuffle(cs)
        page += cs[:args.per_user]; capped += len(cs[args.per_user:])
    items = [dict(c, domain="therapy", pool=c["kw_source"]) for c in page]
    dc.write_jsonl(os.path.join(args.out, "source_items.jsonl"), items)
    summary = {"variant": args.variant, "prompt_sha256": h.checksum(ct.policy(h, args.variant).encode()), "runs": args.runs,
               "classified": len(votes), "by_votes": dict(sorted(collections.Counter(c["votes"] for c in cands).items())),
               "unanimous_by_source": dict(collections.Counter(c["kw_source"] for c in unanimous)),
               "unanimous": len(unanimous), "capped_out": capped, "page": len(items),
               "page_turns_ge6": sum(c["turns"] >= 6 for c in items), "page_turns_ge12": sum(c["turns"] >= 12 for c in items)}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    subprocess.run([sys.executable, os.path.join(HERE, "domain_check.py"), "build", os.path.join(args.out, "source_items.jsonl"),
                    args.out, "--lede", LEDE.format(n=len(items), runs=args.runs, source="LMSYS-Chat-1M" if args.dataset == "lmsys" else "WildChat")], check=True)


if __name__ == "__main__":
    main()
