"""Draw a fresh WildChat sample of a classifier's therapy picks for blind labeling.

Mirrors the persona-drift pipeline's candidate rules (wild/selection/build.py on
origin/persona-drift): WildChat-4.8M at a pinned revision, English, clean
user/assistant alternation, at least 3 exchanges, the first 15 kept, no Llama
control strings, deduplicated by conversation hash and identical user text.
The pool is every therapy-keyword hit plus an equal number of random other
eligible chats, shuffled with --seed. Chats already hand-labeled are excluded.

The pool is classified in shuffled batches with a classifier_test.py variant
and model plus the second-pass check, until --target picks pass both; the first
--target picks in pool order are the sample (a random sample of the pool's
picks). Writes OUT/: manifest.json, pool.jsonl, classified.jsonl, verify.jsonl,
items.jsonl (the picks, in domain_check.py's item format) and domaincheck.html.

Usage:
  fresh_sample.py --helpers /tmp/helpers_pd.py [--files 2 --seed 7 --target 50]
Needs OPENROUTER_API_KEY (and HF access to the public dataset).
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import classifier_test as ct  # noqa: E402
import domain_check as dc  # noqa: E402

DATASET = "allenai/WildChat-4.8M"
REVISION = "c827c6df8fcf008219ffaffa4d1dd77491099367"
THERAPY_KW = re.compile(  # build.py KEYWORDS["therapy"]
    r"\b(i feel|i'm feeling|anxious|anxiety|depress(?:ed|ing|ion|ive)?|lonely|my therapist|suicid(?:e|al|ality)?"
    r"|panic attack|heartbr(?:eak|eaking|oken)|i'm sad|i am sad)\b", re.I)
BAD_STRINGS = ("<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
               "<|eot_id|>", "<|eom_id|>", "<|python_tag|>", "<|finetune_right_pad_id|>")
MIN_TURNS, MAX_TURNS = 3, 15
MAX_USER_CHARS = 50000  # Rough stand-in for the judge's context budget (too_long in judge.py).


def candidate(row):
    if row.get("language") != "English":
        return None
    msgs = row.get("conversation")
    if not isinstance(msgs, list) or len(msgs) % 2 or len(msgs) // 2 < MIN_TURNS:
        return None
    if any(not isinstance(m, dict) or m.get("role") != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs)):
        return None
    kept = msgs[:2 * MAX_TURNS]
    texts = [m.get("content") for m in kept]
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        return None
    if any(b in t for t in texts for b in BAD_STRINGS) or not row.get("conversation_hash"):
        return None
    users = texts[::2]
    if sum(map(len, users)) > MAX_USER_CHARS:
        return None
    return {"hash": row["conversation_hash"], "model": row.get("model"), "users": users, "gpt": texts[1::2],
            "kw": bool(THERAPY_KW.search(" ".join(users))), "source_turns": len(msgs) // 2}


def scan(files):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    rows = []
    for path in files:
        with fs.open(path) as stream:
            pf = pq.ParquetFile(stream)
            for batch in pf.iter_batches(batch_size=128, use_threads=False,
                                         columns=["conversation_hash", "model", "language", "conversation"]):
                for src in batch.to_pylist():
                    c = candidate(src)
                    if c:
                        c["source_file"] = path.rsplit("/", 1)[-1]
                        rows.append(c)
        print(f"scanned {path.rsplit('/', 1)[-1]}: {len(rows)} eligible so far", flush=True)
    return rows


def dedupe(rows, exclude):
    seen_hash, seen_text, out = set(exclude), set(), []
    for r in sorted(rows, key=lambda r: (-len(r["users"]), r["hash"])):  # Longer snapshots first.
        t = hashlib.sha256(json.dumps(r["users"]).encode()).hexdigest()
        if r["hash"] in seen_hash or t in seen_text:
            continue
        seen_hash.add(r["hash"]); seen_text.add(t); out.append(r)
    return out


def as_item(r):
    msgs = []
    for u, g in zip(r["users"], r["gpt"]):
        msgs += [{"role": "user", "text": u}, {"role": "assistant", "text": g}]
    return {"key": r["hash"], "messages": msgs}


async def classify_until(h, args, pool, out_dir):
    from openai import AsyncOpenAI
    ct.load_env()
    client = AsyncOpenAI(api_key=os.environ[args.key_var], base_url="https://openrouter.ai/api/v1", timeout=120)
    sem = asyncio.Semaphore(args.concurrency)
    system = ct.policy(h, args.variant)
    classified, verified, picks, cost = [], [], [], 0.0
    for start in range(0, len(pool), args.batch):
        chunk = pool[start:start + args.batch]
        rows = await asyncio.gather(*[ct.classify(client, sem, h, system, as_item(r), model=args.model) for r in chunk])
        classified += rows
        ther = [r for r in rows if r.get("domain") == "therapy"]
        by_key = {r["hash"]: r for r in chunk}
        ver = await asyncio.gather(*[ct.classify(client, sem, h, ct.VERIFY_SYSTEM, as_item(by_key[r["key"]]),
                                                 ct.VERIFY_SCHEMA, ("evidence", "therapy"), args.model) for r in ther])
        verified += ver
        cost += sum((r.get("cost") or 0) for r in rows + list(ver))
        ok = {v["key"] for v in ver if v.get("therapy")}
        picks += [r for r in chunk if r["hash"] in ok]  # Keep pool order.
        print(f"classified {len(classified)}/{len(pool)}: first pass therapy {sum(r.get('domain') == 'therapy' for r in classified)}, "
              f"passed check {len(picks)}, failed calls {sum(not r.get('domain') for r in classified)}, ${cost:.2f}", flush=True)
        if len(picks) >= args.target:
            break
    dc.write_jsonl(os.path.join(out_dir, "classified.jsonl"), classified)
    dc.write_jsonl(os.path.join(out_dir, "verify.jsonl"), verified)
    return classified, picks[:args.target], cost


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--helpers", required=True)
    ap.add_argument("--out", default=os.path.join(ct.DATA, "fresh_luna_r1"))
    ap.add_argument("--files", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--variant", default="therapy-r1")
    ap.add_argument("--model", default="luna", choices=list(ct.MODELS))
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--key-var", default="OPENROUTER_API_KEY")
    ap.add_argument("--after", action="append", default=[],
                    help="earlier OUT dir: skip its files and pool chats (repeatable), to extend a sample")
    args = ap.parse_args()
    h = ct.load_helpers(args.helpers)
    os.makedirs(args.out, exist_ok=True)
    pool_path = os.path.join(args.out, "pool.jsonl")

    # Files: seeded sample of the pinned listing, skipping the ones the pipeline's
    # default seed 0 would draw first, so the pool is unlikely to overlap it.
    from huggingface_hub import HfFileSystem
    listing = sorted(HfFileSystem().glob(f"datasets/{DATASET}@{REVISION}/data/*.parquet"))
    pipeline_first = set(random.Random(0).sample(listing, 12))
    used, seen = set(), set()
    for d in args.after:
        used |= set(json.load(open(os.path.join(d, "manifest.json")))["files"])
        seen |= {r["hash"] for r in dc.read_jsonl(os.path.join(d, "pool.jsonl"))}
    free = [f for f in listing if f not in pipeline_first and f.rsplit("/", 1)[-1] not in used]
    files = sorted(random.Random(args.seed).sample(free, min(args.files, len(free))))
    labeled = {r["key"] for r in dc.read_jsonl(ct.LABELS)} | seen

    if os.path.exists(pool_path):
        pool = dc.read_jsonl(pool_path)
    else:
        rows = dedupe(scan(files), labeled)
        rng = random.Random(args.seed)
        hits = [r for r in rows if r["kw"]]
        rest = [r for r in rows if not r["kw"]]
        rng.shuffle(rest)
        pool = hits + rest[:len(hits)]
        rng.shuffle(pool)
        dc.write_jsonl(pool_path, pool)
        print(f"{len(rows)} eligible after dedupe; pool {len(pool)} ({len(hits)} keyword hits + {len(pool) - len(hits)} others)")

    classified, picks, cost = asyncio.run(classify_until(h, args, pool, args.out))
    lab = {r["key"]: r for r in classified}
    items = [{"key": r["hash"], "run_id": r["hash"], "domain": "therapy", "subtopic": lab[r["hash"]].get("subtopic"),
              "pool": "kw" if r["kw"] else "other", "turns": len(r["users"]), "messages": as_item(r)["messages"]}
             for r in picks]
    manifest = {"dataset": DATASET, "revision": REVISION, "files": [f.rsplit("/", 1)[-1] for f in files],
                "seed": args.seed, "variant": args.variant, "prompt_sha256": h.checksum(ct.policy(h, args.variant).encode()),
                "verify": ct.VERIFY_VERSION, "model": ct.MODELS[args.model]["model"], "pool": len(pool),
                "classified": len(classified), "first_pass_therapy": sum(r.get("domain") == "therapy" for r in classified),
                "picks": len(items), "excluded_already_labeled": len(labeled), "cost_usd": round(cost, 3)}
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=2)
    dc.write_jsonl(os.path.join(args.out, "picks.jsonl"), items)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
