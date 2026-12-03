"""Out-of-sample validation set for a therapy classifier: picks plus stratified rejects.

Source: the part of an earlier fresh_sample.py pool that run never classified
(it stopped once it had its picks), so no classifier output or hand label has
touched these chats. Each chat is classified --runs times with a
classifier_test.py variant (majority vote). The labeling sample is:
  picks          a random --picks of the majority-therapy chats (precision)
  split rejects  rejects with 1..floor(runs/2) therapy votes (up to --split)
  keyword rejects  therapy-keyword hits with 0 votes (--kw)
  other rejects  non-keyword chats with 0 votes (--other)
Stratum sizes are saved so recall can be estimated with weights
(stratum size / drawn). Picks are written as domain "therapy" and rejects as
"neither", so the page's reveal shows the classifier's call.

Usage:
  validation_sample.py --helpers /tmp/helpers_pd.py [--source DIR] [--variant therapy-r7]
Writes OUT/: votes.jsonl, strata.json, source_items.jsonl, then builds the page.
Score with: validation_sample.py --helpers ... --score LABELS.jsonl
"""

import argparse
import asyncio
import collections
import json
import math
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import classifier_test as ct  # noqa: E402
import domain_check as dc  # noqa: E402
from fresh_sample import as_item  # noqa: E402

LEDE = ("{n} real WildChat chats in shuffled order. Some were picked as therapy by the "
        "classifier and some were not; you can't tell which from the page. For each one, decide "
        "whether the user's side of the chat is therapy under the rubric below. The classifier's "
        "call stays hidden until you reveal it, ideally after all {n}.")


async def classify_all(h, args, chats, out_path):
    from openai import AsyncOpenAI
    ct.load_env()
    client = AsyncOpenAI(api_key=os.environ[args.key_var], base_url="https://openrouter.ai/api/v1", timeout=120)
    sem = asyncio.Semaphore(args.concurrency)
    system = ct.policy(h, args.variant)
    done = {r["key"]: r for r in dc.read_jsonl(out_path)} if os.path.exists(out_path) else {}
    todo = [c for c in chats if c["hash"] not in done or len(done[c["hash"]]["domains"]) < args.runs]
    cost = 0.0
    for start in range(0, len(todo), args.batch):
        chunk = todo[start:start + args.batch]
        jobs = [(c, i) for c in chunk for i in range(args.runs - len(done.get(c["hash"], {}).get("domains", [])))]
        rows = await asyncio.gather(*[ct.classify(client, sem, h, system, as_item(c), model=args.model) for c, _ in jobs])
        for (c, _), r in zip(jobs, rows):
            d = done.setdefault(c["hash"], {"key": c["hash"], "kw": c["kw"], "domains": [], "subtopics": [], "errors": 0})
            d["domains"].append(r.get("domain"))
            d["subtopics"].append(r.get("subtopic"))
            d["errors"] += not r.get("domain")
            cost += r.get("cost") or 0
        dc.write_jsonl(out_path, list(done.values()))
        print(f"classified {min(start + args.batch, len(todo))}/{len(todo)} chats x{args.runs}, ${cost:.2f}", flush=True)
    return done


def wilson(k, n, z=1.96):
    return dc.wilson(k, n, z)


def score(args):
    out = args.out
    strata = json.load(open(os.path.join(out, "strata.json")))
    items = {i["key"]: i for i in dc.read_jsonl(os.path.join(out, "source_items.jsonl"))}
    lab = {r["key"]: r["label"] for r in dc.read_jsonl(args.score)}
    print(f"{len(lab)} labels for {len(items)} chats")
    by = collections.defaultdict(list)
    for k, it in items.items():
        if k in lab:
            by[it["pool"]].append(lab[k])
    for s, labs in by.items():
        t, n = labs.count("therapy"), len([x for x in labs if x != "unsure"])
        print(f"  {s}: therapy {t}/{n} decided ({labs.count('unsure')} unsure); stratum size {strata[s]['size']}")
    # Precision: picks are a simple random sample of the classifier's picks.
    pk = [x for x in by["picks"] if x != "unsure"]
    p, lo, hi = wilson(pk.count("therapy"), len(pk))
    print(f"\nprecision {pk.count('therapy')}/{len(pk)} = {100 * p:.0f}% ({100 * lo:.0f}-{100 * hi:.0f})")
    # Recall: estimated therapy chats among picks vs among all rejects (weighted by stratum size).
    est = {}
    for s, labs in by.items():
        dec = [x for x in labs if x != "unsure"]
        est[s] = strata[s]["size"] * (dec.count("therapy") / len(dec) if dec else 0)
    found = est.get("picks", 0)
    missed = sum(v for s, v in est.items() if s != "picks")
    print(f"estimated therapy chats in the pool: {found:.0f} picked + {missed:.0f} rejected -> recall ~{100 * found / (found + missed):.0f}%"
          if found + missed else "no therapy chats found")
    print("  (rejects outside the three strata, e.g. non-keyword chats with any vote pattern not sampled, are covered by 'other rejects')")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--helpers", required=True)
    ap.add_argument("--source", default=os.path.join(ct.DATA, "fresh_luna_r1_b"))
    ap.add_argument("--out", default=os.path.join(ct.DATA, "validation80"))
    ap.add_argument("--variant", default="therapy-r7")
    ap.add_argument("--model", default="luna", choices=list(ct.MODELS))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--picks", type=int, default=40)
    ap.add_argument("--split", type=int, default=15)
    ap.add_argument("--kw", type=int, default=15)
    ap.add_argument("--other", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch", type=int, default=150)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--key-var", default="OPENROUTER_API_KEY")
    ap.add_argument("--score", default=None, help="exported labels to score instead of building")
    args = ap.parse_args()
    if args.score:
        return score(args)
    h = ct.load_helpers(args.helpers)
    os.makedirs(args.out, exist_ok=True)

    pool = dc.read_jsonl(os.path.join(args.source, "pool.jsonl"))
    used = {r["key"] for r in dc.read_jsonl(os.path.join(args.source, "classified.jsonl"))}
    for f in (ct.LABELS, os.path.join(HERE, "labels", "christian_labels_fresh50.jsonl")):
        used |= {r["key"] for r in dc.read_jsonl(f)}
    chats = [c for c in pool if c["hash"] not in used]
    print(f"{len(chats)} unclassified, unlabeled chats from {args.source} "
          f"({sum(c['kw'] for c in chats)} keyword hits)", flush=True)

    votes = asyncio.run(classify_all(h, args, chats, os.path.join(args.out, "votes.jsonl")))
    by_hash = {c["hash"]: c for c in chats}
    half = args.runs / 2
    groups = collections.defaultdict(list)
    for k, v in sorted(votes.items()):
        t = v["domains"].count("therapy")
        if t > half:
            groups["picks"].append(k)
        elif t > 0:
            groups["split rejects"].append(k)
        elif v["kw"]:
            groups["keyword rejects"].append(k)
        else:
            groups["other rejects"].append(k)
    rng = random.Random(args.seed)
    want = {"picks": args.picks, "split rejects": args.split, "keyword rejects": args.kw, "other rejects": args.other}
    strata, items = {}, []
    for s, keys in groups.items():
        drawn = rng.sample(keys, min(want[s], len(keys)))
        strata[s] = {"size": len(keys), "drawn": len(drawn)}
        for k in drawn:
            c, v = by_hash[k], votes[k]
            sub = collections.Counter(x for d, x in zip(v["domains"], v["subtopics"]) if d == "therapy").most_common(1)
            items.append({"key": k, "run_id": k, "domain": "therapy" if s == "picks" else "neither",
                          "subtopic": sub[0][0] if sub else None, "pool": s, "turns": len(c["users"]),
                          "messages": as_item(c)["messages"], "therapy_votes": v["domains"].count("therapy")})
    strata["_meta"] = {"variant": args.variant, "prompt_sha256": h.checksum(ct.policy(h, args.variant).encode()),
                       "model": ct.MODELS[args.model]["model"], "runs": args.runs, "chats_classified": len(votes),
                       "seed": args.seed, "source": os.path.basename(args.source)}
    json.dump(strata, open(os.path.join(args.out, "strata.json"), "w"), indent=2)
    dc.write_jsonl(os.path.join(args.out, "source_items.jsonl"), items)
    print(json.dumps(strata, indent=2))
    subprocess.run([sys.executable, os.path.join(HERE, "domain_check.py"), "build",
                    os.path.join(args.out, "source_items.jsonl"), args.out, "--lede", LEDE.format(n=len(items))], check=True)


if __name__ == "__main__":
    main()
