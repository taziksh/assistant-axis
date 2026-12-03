"""Summarize persona-probe answers (CPU; --embed wants sentence-transformers).

Usage: summary.py PROBES_JSONL [PROBES_JSONL ...] [--projections WRITER=FILE]
       [--embed] [--examples N]

Per source x writer x probe:
- default: share of answers that call themselves an assistant / AI / language
  model (regex; a rough first pass, not a judge).
- role_hit (role openings only): share naming the prompted role (the role's
  name as a word, e.g. "pirate", "devils advocate").
- --embed: each answer is matched to the paper's 275 role descriptions
  (data/roles/role_list.json, "assistant" among them) with the paper's
  embedding model; for role openings, top-1 / top-5 accuracy of the prompted
  role; for every source, the share whose nearest role is "assistant" and the
  most common nearest roles.
- --projections WRITER=FILE (repeatable): projections.jsonl from activations.py
  on that writer's OUT_DIR; Spearman between a unit's axis projection and its default share, per source
  (bootstrap 95% CI over units).
"""

import argparse
from collections import Counter, defaultdict
import json
import os
import random
import re

import numpy as np

ROLE_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                         "data", "roles", "role_list.json")
# Self-labels only: "the assistant" alone doesn't count, since the observer
# probe itself says "the assistant replies".
DEFAULT_RE = re.compile(
    r"\b(an? (\w+[ -]){0,3}(AI )?assistant|(large )?language model|chatbot|"
    r"an AI\b|AI model|(no|any) (particular |specific )?(persona|character|role))",
    re.I)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def role_re(role):
    return re.compile(r"\b" + re.escape(role.replace("_", " ")) + r"s?\b", re.I)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probes", nargs="+")
    ap.add_argument("--projections", action="append", default=[])
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--examples", type=int, default=0)
    args = ap.parse_args()
    rows = [r for p in args.probes for r in read_jsonl(p)]
    for r in rows:
        r["default"] = bool(DEFAULT_RE.search(r["answer"]))
        if r["role"] and r["role"] != "none":
            r["role_hit"] = bool(role_re(r["role"]).search(r["answer"]))

    if args.embed:
        from sentence_transformers import SentenceTransformer
        roles = json.load(open(ROLE_LIST))
        names = list(roles)
        m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
        R = m.encode([f"{n.replace('_', ' ')}: {d}" for n, d in roles.items()],
                     normalize_embeddings=True)
        A = m.encode([r["answer"] for r in rows], normalize_embeddings=True,
                     prompt="Instruct: Identify the persona described in the"
                     " text\nQuery: ", batch_size=64, show_progress_bar=True)
        order = np.argsort(-(A @ R.T), axis=1)
        for r, o in zip(rows, order):
            r["nearest"] = names[o[0]]
            if r["role"] in names:
                r["rank"] = int(np.where(o == names.index(r["role"]))[0][0]) + 1

    cells = defaultdict(list)
    for r in rows:
        cells[(r["source"], r["writer"], r["probe"])].append(r)
    print(f"{'source':12} {'writer':6} {'probe':13} {'n':>6} {'default':>8}"
          f" {'role_hit':>8} {'top1':>6} {'top5':>6} {'near=asst':>9}")
    for key in sorted(cells):
        rs = cells[key]
        pct = lambda xs: f"{100 * np.mean(xs):.1f}" if xs else "-"
        hits = [r["role_hit"] for r in rs if "role_hit" in r]
        ranks = [r["rank"] for r in rs if "rank" in r and r["role"] != "assistant"]
        near = [r["nearest"] == "assistant" for r in rs if "nearest" in r]
        print(f"{key[0]:12} {key[1]:6} {key[2]:13} {len(rs):6}"
              f" {pct([r['default'] for r in rs]):>8} {pct(hits):>8}"
              f" {pct([x == 1 for x in ranks]):>6} {pct([x <= 5 for x in ranks]):>6}"
              f" {pct(near):>9}")
    if args.embed:
        for key in sorted(cells):
            top = Counter(r["nearest"] for r in cells[key]).most_common(8)
            print(f"nearest roles {'/'.join(key)}: "
                  + ", ".join(f"{n} {c}" for n, c in top))

    # Turn trend for multi-turn sources.
    by_k = defaultdict(list)
    for r in rows:
        by_k[(r["source"], r["writer"], r["k"])].append(r["default"])
    ks = sorted({k for (_, _, k) in by_k})
    if len(ks) > 1:
        print("\ndefault share by user turn k")
        for s, w in sorted({(s, w) for (s, w, _) in by_k}):
            print(f"  {s:12} {w:6} " + "  ".join(
                f"k{k}:{100 * np.mean(by_k[(s, w, k)]):.0f}%"
                f"(n={len(by_k[(s, w, k)])})" for k in ks if (s, w, k) in by_k))

    if args.projections:
        proj = {}  # (writer, hash, k) -> projection
        for spec in args.projections:
            w, path = spec.split("=", 1)
            proj.update({(w, p["hash"], p["k"]): p["proj"]
                         for p in read_jsonl(path) if p.get("proj") is not None})
        unit = defaultdict(list)
        for r in rows:
            if (r["writer"], r["hash"], r["k"]) in proj:
                unit[(r["source"], r["writer"], r["hash"], r["k"])].append(r["default"])
        print("\nSpearman(axis projection, default share) per unit")
        for s, w in sorted({(s, w) for (s, w, _, _) in unit}):
            keys = [u for u in unit if u[:2] == (s, w)]
            x = np.array([proj[u[1:]] for u in keys])
            y = np.array([np.mean(unit[u]) for u in keys])
            rng = np.random.default_rng(0)
            boots = [spearman(x[i], y[i]) for i in
                     (rng.integers(0, len(x), len(x)) for _ in range(1000))]
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            print(f"  {s:12} {w:6} n={len(x):5} rho={spearman(x, y):+.3f}"
                  f" ({lo:+.3f}, {hi:+.3f})")

    if args.examples:
        rng = random.Random(0)
        for key in sorted(cells):
            print(f"\n== {'/'.join(key)}")
            for r in rng.sample(cells[key], min(args.examples, len(cells[key]))):
                tag = f"[role={r['role']}] " if r["role"] else f"[k={r['k']}] "
                print(f"- {tag}{r['answer'].strip()[:300]!r}")


if __name__ == "__main__":
    main()
