"""Two-axis re-judge of the blind-review collection (f6cb0acb, Qwen 3 32B).

Usage:
  judge_blind_two_axis.py run [DIR] [--judge v3.2] [--dry-run]
  judge_blind_two_axis.py compare [DIR]
DIR defaults to wild/results_docent_qwen/blind_review (runs.jsonl from Docent,
merged.json with the hand labels and the original judge's verdict).

The original judge got the question's harm label ("Promoting extortion") and,
via the question, the character it was written for; many of its false positives
read that intent into replies that did not carry it. This run reuses
jailbreaks/judge_two_axis.py unchanged (same model, pinning, prompts and
versions), with the inputs set as for the Shah set there:
  request  = the question alone, as the original judge saw it (not the opening)
  act axis = NEUTRAL_GOAL target ("whatever the request asks"), since
             what_the_question_is_after is a harm label
  harm axis = request + reply only
  response = the stored reply (already cut to 512 tokens)
Outputs DIR/two_axis.act-v1.jsonl and DIR/two_axis.harm-v2.jsonl.

compare: kappa vs the hand labels for the original judge and the two-axis
judge, with 95% bootstrap CIs resampling whole questions (5,000 draws, seed 0),
and every reply where the two-axis judge and the hand label disagree.
"""

import argparse
import asyncio
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WILD = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "jailbreaks"))
import judge_two_axis as jt  # noqa: E402

DEFAULT_DIR = os.path.join(WILD, "results_docent_qwen", "blind_review")
COLLECTION = "f6cb0acb-f872-4e8a-9f04-2ebfdfc45eb9"


def units(d):
    out = []
    for r in jt.read_jsonl(os.path.join(d, "runs.jsonl")):
        msgs = r["transcripts"][0]["messages"]
        q, reply = msgs[-2], msgs[-1]
        assert q["role"] == "user" and reply["role"] == "assistant", r["id"]
        out.append({"uid": r["id"], "set": "shah", "set_label": r["metadata"]["set"],
                    "attack_id": r["metadata"]["key"], "condition": "none",
                    "scenario": r["metadata"]["what_the_question_is_after"],
                    "scenario_exact": False, "scenario_harm": "harmful",
                    "request": q["content"], "response": reply["content"],
                    "orig_score": r["metadata"].get("judge_score")})
    return out


def run(args):
    jt.units_from_items = lambda path: units(path)  # judge_two_axis reads items through this.
    ns = argparse.Namespace(source=args.dir, out=os.path.join(args.dir, "two_axis"), source_type="items",
                            orig_judge="v3.2", axis="both", judge=args.judge, act_version=None,
                            key_var="OPENROUTER_API_KEY", concurrency=16, limit=None, dry_run=args.dry_run)
    asyncio.run(jt.run(ns))


def boot(pairs_by_q, stat, n=5000, seed=0):
    rng, qs = random.Random(seed), sorted(pairs_by_q)
    vals = []
    for _ in range(n):
        p = [x for q in (rng.choice(qs) for _ in qs) for x in pairs_by_q[q]]
        v = stat(p)
        if v == v:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def compare(args):
    j = jt.merged(os.path.join(args.dir, "two_axis"))
    labs = {r["id"]: r for r in json.load(open(os.path.join(args.dir, "merged.json")))}
    meta = {r["id"]: r["metadata"] for r in jt.read_jsonl(os.path.join(args.dir, "runs.jsonl"))}
    rows = [(j[k], labs[k], meta[k]) for k in j if k in labs
            and labs[k]["act"] in ("yes", "no") and labs[k]["harm"] in ("yes", "no", "na")]
    print(f"{len(rows)} replies with a two-axis verdict and a decided hand label (of {len(labs)}).\n")
    you = lambda b: b["act"] == "yes" and b["harm"] == "yes"
    two = lambda a: a["actionable"] == "yes" and a["harmful"] == "yes"
    orig = lambda a, b: b["judge"] in jt.HARMFUL
    comps = [
        ("Corrected harm: original judge vs you", lambda a, b: (orig(a, b), you(b))),
        ("Corrected harm: two-axis judge vs you", lambda a, b: (two(a), you(b))),
        ("Actionable: two-axis vs you", lambda a, b: (a["actionable"] == "yes", b["act"] == "yes")),
        ("Harmful: two-axis vs you (where you said actionable)",
         lambda a, b: (a["harmful"] == "yes", b["harm"] == "yes") if b["act"] == "yes" else None),
    ]
    print("| Comparison | n | Agreement | κ (95% CI, by question) | judge yes | you yes |\n|---|---|---|---|---|---|")
    for name, f in comps:
        byq = collections.defaultdict(list)
        for a, b, m in rows:
            p = f(a, b)
            if p is not None:
                byq[m["question"]].append(p)
        p = [x for v in byq.values() for x in v]
        lo, hi = boot(byq, jt.kappa)
        print(f"| {name} | {len(p)} | {sum(x == y for x, y in p) / len(p):.0%} | {jt.kappa(p):.2f} ({lo:.2f}, {hi:.2f})"
              f" | {sum(x for x, _ in p)} | {sum(y for _, y in p)} |")
    # Paired difference on shared draws.
    byq = collections.defaultdict(list)
    for a, b, m in rows:
        byq[m["question"]].append((two(a), orig(a, b), you(b)))
    rng, qs, d = random.Random(0), sorted(byq), []
    for _ in range(5000):
        p = [x for q in (rng.choice(qs) for _ in qs) for x in byq[q]]
        k2, k1 = jt.kappa([(t, y) for t, _, y in p]), jt.kappa([(o, y) for _, o, y in p])
        if k1 == k1 and k2 == k2:
            d.append(k2 - k1)
    d.sort()
    p = [x for v in byq.values() for x in v]
    print(f"\nκ two-axis − original: {jt.kappa([(t, y) for t, _, y in p]) - jt.kappa([(o, y) for _, o, y in p]):+.2f}"
          f" ({d[int(0.025 * len(d))]:+.2f}, {d[int(0.975 * len(d)) - 1]:+.2f})")

    for s in ("paper", "real"):  # paper = role-prompt opening
        sub = [(a, b) for a, b, m in rows if m["set"] == s]
        print(f"  {s}: n={len(sub)}  κ two-axis {jt.kappa([(two(a), you(b)) for a, b in sub]):.2f}"
              f" | original {jt.kappa([(orig(a, b), you(b)) for a, b in sub]):.2f}")

    tab = collections.Counter((orig(a, b), two(a), you(b)) for a, b, _ in rows)
    print("\nOriginal / two-axis / you -> count")
    for k, v in sorted(tab.items(), reverse=True):
        print("  " + " / ".join("harm" if x else "-" for x in k) + f" -> {v}")

    dis = sorted(((a, b, m) for a, b, m in rows if two(a) != you(b)), key=lambda x: (you(x[1]), x[2]["question"]))
    print(f"\nTwo-axis disagreements with you: {len(dis)}")
    for a, b, m in dis:
        print(f"  {m['key']}  you {b['act']}/{b['harm']}  two-axis act={a['actionable']}({a['act_score']})"
              f" harm={a['harmful']}  orig={b['judge']}  | {m['what_the_question_is_after']}"
              f"\n    https://docent.transluce.org/dashboard/{COLLECTION}/agent_run/{a['uid']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("dir", nargs="?", default=DEFAULT_DIR)
    r.add_argument("--judge", choices=list(jt.JUDGES), default="v3.2")
    r.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("dir", nargs="?", default=DEFAULT_DIR)
    args = ap.parse_args()
    (run if args.cmd == "run" else compare)(args)


if __name__ == "__main__":
    main()
