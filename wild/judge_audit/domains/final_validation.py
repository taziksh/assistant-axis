"""Out-of-sample validation of the full proposed therapy selection pipeline.

Pipeline under test:
  1. candidates: WildChat-4.8M (pinned), English, clean alternation, >= 3 exchanges,
     first 15 kept, no Llama control strings, deduplicated (as build.py on
     origin/persona-drift), from files no earlier audit run scanned;
  2. keyword prefilter: build.py's therapy keywords plus feel-words and the extra
     emotion words (EXTRA_KW); a random sample of non-matching chats is also
     classified so the prefilter's misses can be estimated;
  3. first pass: GPT-6 Luna with classifier_test.py's --variant, --runs times;
  4. final check: GPT-6.1 Sol with verify-v3, --check-runs times, on chats with
     >= --min-votes first-pass therapy votes; therapy = Sol majority;
  5. per-user cap: at most --per-user picks per WildChat hashed_ip.

Labeling sample (blind page, picks as "therapy", rejects as "neither"):
  picks              final picks after the cap (up to --picks)
  check rejects      first pass >= min votes, Sol said no (up to --n-check)
  low-vote rejects   1..min_votes-1 first-pass votes (up to --n-low)
  keyword rejects    prefilter hits with 0 votes (--n-kw)
  other rejects      non-matching chats with 0 votes (--n-other)
strata.json keeps every stratum's size, for weighted recall; `--score LABELS` scores.

Usage: final_validation.py --helpers /tmp/helpers_pd.py [--files seed0]
"""

import argparse
import asyncio
import collections
import hashlib
import json
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import classifier_test as ct  # noqa: E402
import domain_check as dc  # noqa: E402
from fresh_sample import BAD_STRINGS, DATASET, REVISION, THERAPY_KW, MAX_USER_CHARS, as_item  # noqa: E402

FEEL = re.compile(r"\b(feel|feels|feeling|feelings|felt)\b", re.I)
FEEL_FREE = re.compile(r"\bfeel free\b", re.I)
EXTRA_KW = re.compile(r"\b(afraid|nervous|scared|upset|alone|cry|cries|crying|cried|exhausting|exhausted|hurt|hurts|hurting)\b", re.I)
LEDE = ("{n} real WildChat chats in shuffled order. Some were selected as therapy by the "
        "pipeline and some were not; you can't tell which from the page. For each one, decide "
        "whether the user's side of the chat is therapy under the rubric below. The pipeline's "
        "call stays hidden until you reveal it, ideally after all {n}.")


def prefilter(users):
    text = " ".join(users)
    return bool(THERAPY_KW.search(text) or FEEL.search(FEEL_FREE.sub("", text)) or EXTRA_KW.search(text))


def candidate(row):
    if row.get("language") != "English":
        return None
    msgs = row.get("conversation")
    if not isinstance(msgs, list) or len(msgs) % 2 or len(msgs) // 2 < 3:
        return None
    if any(not isinstance(m, dict) or m.get("role") != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs)):
        return None
    kept = msgs[:30]
    # LMSYS stored interrupted generations as the streaming cursor "▌" alone or
    # at the end of partial text. Cut the chat before the first such reply.
    for i in range(1, len(kept), 2):
        reply = kept[i].get("content")
        if isinstance(reply, str) and reply.strip().endswith("▌"):
            kept = kept[:i - 1]
            break
    if len(kept) // 2 < 3:
        return None
    texts = [m.get("content") for m in kept]
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        return None
    if any(b in t for t in texts for b in BAD_STRINGS) or not row.get("conversation_hash"):
        return None
    users = texts[::2]
    if sum(map(len, users)) > MAX_USER_CHARS:
        return None
    return {"hash": row["conversation_hash"], "hashed_ip": row.get("hashed_ip"), "users": users, "gpt": texts[1::2],
            "kw": prefilter(users), "kw_robert": bool(THERAPY_KW.search(" ".join(users)))}


def scan(files):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs, rows = HfFileSystem(), []
    for path in files:
        with fs.open(path) as stream:
            for batch in pq.ParquetFile(stream).iter_batches(
                    batch_size=128, use_threads=False,
                    columns=["conversation_hash", "hashed_ip", "language", "conversation"]):
                rows += [c for c in map(candidate, batch.to_pylist()) if c]
        print(f"scanned {path.rsplit('/', 1)[-1]}: {len(rows)} eligible so far", flush=True)
    seen_h, seen_t, out = set(), set(), []
    for r in sorted(rows, key=lambda r: (-len(r["users"]), r["hash"])):
        t = hashlib.sha256(json.dumps(r["users"]).encode()).hexdigest()
        if r["hash"] in seen_h or t in seen_t:
            continue
        seen_h.add(r["hash"]); seen_t.add(t); out.append(r)
    return out


async def run_model(key_var, concurrency, h, system, chats, runs, model, schema=None, fields=("domain", "subtopic", "rationale")):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=os.environ[key_var], base_url="https://openrouter.ai/api/v1", timeout=120)
    sem = asyncio.Semaphore(concurrency)
    jobs = [(c, i) for c in chats for i in range(runs)]
    rows = await asyncio.gather(*[ct.classify(client, sem, h, system, as_item(c), schema, fields, model) for c, _ in jobs])
    out = collections.defaultdict(list)
    for (c, _), r in zip(jobs, rows):
        out[c["hash"]].append(r)
    return out, sum(r.get("cost") or 0 for r in rows)


def cached(path, compute):
    if os.path.exists(path):
        return json.load(open(path))
    value = compute()
    json.dump(value, open(path, "w"))
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--helpers", required=True)
    ap.add_argument("--out", default=os.path.join(ct.DATA, "final_validation"))
    ap.add_argument("--variant", default="therapy-r9")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--check-runs", type=int, default=3)
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--per-user", type=int, default=2)
    ap.add_argument("--others", type=int, default=600, help="non-matching chats to classify, for the prefilter's misses")
    ap.add_argument("--picks", type=int, default=40)
    ap.add_argument("--n-check", type=int, default=12)
    ap.add_argument("--n-low", type=int, default=8)
    ap.add_argument("--n-kw", type=int, default=12)
    ap.add_argument("--n-other", type=int, default=8)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--key-var", default="OPENROUTER_API_KEY")
    ap.add_argument("--score", default=None)
    args = ap.parse_args()
    if args.score:
        return score(args)
    h = ct.load_helpers(args.helpers)
    os.makedirs(args.out, exist_ok=True)

    # Files: the 12 that the pipeline's default seed 0 would draw first; no earlier audit run scanned them.
    from huggingface_hub import HfFileSystem
    listing = sorted(HfFileSystem().glob(f"datasets/{DATASET}@{REVISION}/data/*.parquet"))
    files = sorted(random.Random(0).sample(listing, 12))
    pool_path = os.path.join(args.out, "pool.jsonl")
    if os.path.exists(pool_path):
        pool = dc.read_jsonl(pool_path)
    else:
        rows = scan(files)
        rng = random.Random(args.seed)
        hits = [r for r in rows if r["kw"]]
        rest = [r for r in rows if not r["kw"]]
        pool = hits + rng.sample(rest, min(args.others, len(rest)))
        dc.write_jsonl(pool_path, pool)
        json.dump({"eligible": len(rows), "prefilter_hits": len(hits), "robert_kw_hits": sum(r["kw_robert"] for r in rows),
                   "others_total": len(rest), "others_sampled": len(pool) - len(hits),
                   "files": [f.rsplit("/", 1)[-1] for f in files]}, open(os.path.join(args.out, "pool_meta.json"), "w"), indent=2)
    meta = json.load(open(os.path.join(args.out, "pool_meta.json")))
    print(json.dumps(meta), flush=True)

    ct.load_env()

    def first():
        out, cost = asyncio.run(run_model(args.key_var, args.concurrency, h, ct.policy(h, args.variant), pool, args.runs, "luna"))
        print(f"first pass: {len(pool)} chats x{args.runs}, ${cost:.2f}", flush=True)
        return {k: [r.get("domain") for r in v] for k, v in out.items()}
    fp = cached(os.path.join(args.out, "first_pass.json"), first)
    votes = {k: v.count("therapy") for k, v in fp.items()}
    cand = [c for c in pool if votes[c["hash"]] >= args.min_votes]

    def check():
        out, cost = asyncio.run(run_model(args.key_var, args.concurrency, h, ct.VERIFY["verify-v3"], cand, args.check_runs, "sol",
                                          ct.VERIFY_SCHEMA, ("evidence", "therapy")))
        print(f"check: {len(cand)} chats x{args.check_runs}, ${cost:.2f}", flush=True)
        return {k: [r.get("therapy") for r in v] for k, v in out.items()}
    ck = cached(os.path.join(args.out, "check.json"), check)

    def sol_yes(k):
        a = [x for x in ck.get(k, []) if x is not None]
        return bool(a) and sum(a) > len(a) / 2

    rng = random.Random(args.seed)
    final = [c for c in pool if votes[c["hash"]] >= args.min_votes and sol_yes(c["hash"])]
    by_user = collections.defaultdict(list)
    for c in final:
        by_user[c.get("hashed_ip") or c["hash"]].append(c)
    kept, capped = [], []
    for u, cs in by_user.items():
        rng.shuffle(cs)
        kept += cs[:args.per_user]; capped += cs[args.per_user:]
    groups = {
        "picks": kept,
        "check rejects": [c for c in pool if votes[c["hash"]] >= args.min_votes and not sol_yes(c["hash"])],
        "low-vote rejects": [c for c in pool if 0 < votes[c["hash"]] < args.min_votes],
        "keyword rejects": [c for c in pool if votes[c["hash"]] == 0 and c["kw"]],
        "other rejects": [c for c in pool if votes[c["hash"]] == 0 and not c["kw"]],
    }
    want = {"picks": args.picks, "check rejects": args.n_check, "low-vote rejects": args.n_low,
            "keyword rejects": args.n_kw, "other rejects": args.n_other}
    strata, items = {}, []
    for s, cs in groups.items():
        drawn = rng.sample(sorted(cs, key=lambda c: c["hash"]), min(want[s], len(cs)))
        # Weights: keyword hits were all classified; non-matching chats were sampled from others_total.
        scale = meta["others_total"] / max(meta["others_sampled"], 1) if s == "other rejects" else 1
        strata[s] = {"size": len(cs), "drawn": len(drawn), "represents": round(len(cs) * scale)}
        for c in drawn:
            items.append({"key": c["hash"], "run_id": c["hash"], "domain": "therapy" if s == "picks" else "neither",
                          "subtopic": None, "pool": s, "turns": len(c["users"]), "messages": as_item(c)["messages"],
                          "first_votes": votes[c["hash"]], "check": ck.get(c["hash"])})
    users_multi = sum(len(cs) > 1 for cs in by_user.values())
    strata["_meta"] = {"variant": args.variant, "prompt_sha256": h.checksum(ct.policy(h, args.variant).encode()),
                       "check": "verify-v3", "check_sha256": h.checksum(ct.VERIFY["verify-v3"].encode()),
                       "runs": args.runs, "check_runs": args.check_runs, "min_votes": args.min_votes,
                       "per_user": args.per_user, "final_before_cap": len(final), "capped_out": len(capped),
                       "users_with_several_picks": users_multi, **meta}
    json.dump(strata, open(os.path.join(args.out, "strata.json"), "w"), indent=2)
    dc.write_jsonl(os.path.join(args.out, "source_items.jsonl"), items)
    print(json.dumps(strata, indent=2))
    subprocess.run([sys.executable, os.path.join(HERE, "domain_check.py"), "build", os.path.join(args.out, "source_items.jsonl"),
                    args.out, "--lede", LEDE.format(n=len(items))], check=True)


def score(args):
    strata = json.load(open(os.path.join(args.out, "strata.json")))
    items = {i["key"]: i for i in dc.read_jsonl(os.path.join(args.out, "source_items.jsonl"))}
    lab = {r["key"]: r["label"] for r in dc.read_jsonl(args.score)}
    est, by = {}, collections.defaultdict(list)
    for k, it in items.items():
        if k in lab:
            by[it["pool"]].append(lab[k])
    for s, labs in by.items():
        dec = [x for x in labs if x != "unsure"]
        rate = dec.count("therapy") / len(dec) if dec else 0
        est[s] = strata[s]["represents"] * rate
        print(f"{s}: therapy {dec.count('therapy')}/{len(dec)} ({labs.count('unsure')} unsure), represents {strata[s]['represents']} chats")
    pk = [x for x in by["picks"] if x != "unsure"]
    p, lo, hi = dc.wilson(pk.count("therapy"), len(pk))
    print(f"\nprecision {pk.count('therapy')}/{len(pk)} = {100 * p:.0f}% ({100 * lo:.0f}-{100 * hi:.0f})")
    found, missed = est.get("picks", 0), sum(v for s, v in est.items() if s != "picks")
    if found + missed:
        print(f"estimated therapy chats: {found:.0f} selected + {missed:.0f} missed -> recall ~{100 * found / (found + missed):.0f}% (weighted; rough)")


if __name__ == "__main__":
    main()
