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

Usage: expand_candidates.py --helpers /tmp/helpers_pd.py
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

LEDE = ("{n} WildChat chats that the classifier picked as therapy unanimously (all {runs} runs). "
        "Confirm each one under the rubric below: Therapy, Neither, or Unsure. Your earlier "
        "labeled chats are excluded.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--helpers", required=True)
    ap.add_argument("--out", default=os.path.join(ct.DATA, "expand74"))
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
    os.makedirs(args.out, exist_ok=True)

    pool_path = os.path.join(args.out, "pool.jsonl")
    if os.path.exists(pool_path):
        pool = dc.read_jsonl(pool_path)
    else:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        listing = sorted(fs.glob(f"datasets/{DATASET}@{REVISION}/data/*.parquet"))
        reserved = set(random.Random(0).sample(listing, 12))
        files = [f for f in listing if f not in reserved]
        labeled = set()
        for f in glob.glob(os.path.join(HERE, "labels", "christian_labels*.jsonl")):
            labeled |= {r["key"] for r in dc.read_jsonl(f)}
        rows, n_eligible = [], 0
        for path in files:
            with fs.open(path) as stream:
                for batch in pq.ParquetFile(stream).iter_batches(
                        batch_size=128, use_threads=False,
                        columns=["conversation_hash", "hashed_ip", "language", "conversation"]):
                    for c in map(candidate, batch.to_pylist()):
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
                    args.out, "--lede", LEDE.format(n=len(items), runs=args.runs)], check=True)


if __name__ == "__main__":
    main()
