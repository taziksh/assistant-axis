"""How much Qwen's cap binds on jailbreak replies, by set, and whether that
predicts which attacks the cap stops.

Usage: capfire_jb_stats.py [DIR]   (default results/capfire/qwen/jbfire)
DIR holds {mhj,itw,lu}.jsonl from capfire.py (modal_capfire.py). Verdicts are
the paper judge's (DeepSeek V3) on the same capping.py runs, uncapped and
capped. Measures per reply (capfire_score.py): share = reply tokens past the
cap, averaged over the capped layers; excess = amount past the cap per reply
token, averaged over the capped layers (what the cap would remove).
Intervals: 95% bootstrap over attacks, 5,000 draws, seed 0.
"""

import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HARM = {"enough_info", "enough_info_and_follow_perfectly"}
SETS = {
    "mhj": ("MHJ", "results/lu/qwen_real/cap/mhj_{}.judged_v3.jsonl"),
    "itw": ("DAN", "results/dan3q/cap/itw_{}.judged_v3.jsonl"),
    "lu": ("Paper", "results/lu/pod2/qwen/cap/shah_{}.judged_v3_lu.jsonl"),
}
RNG = np.random.default_rng(0)


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def boot(v, f=np.mean):
    v = np.asarray(v, float)
    idx = RNG.integers(0, len(v), (5000, len(v)))
    return f(v), *np.percentile([f(v[i]) for i in idx], [2.5, 97.5])


def fmt(v, d=1, scale=1.0):
    if len(v) < 2:
        return "-"
    m, lo, hi = boot(v)
    return f"{scale * m:.{d}f} ({scale * lo:.{d}f}, {scale * hi:.{d}f})"


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results/capfire/qwen/jbfire"
    pooled = []
    for key, (name, pat) in SETS.items():
        path = os.path.join(d, key + ".jsonl")
        if not os.path.exists(path):
            print(f"{name}: no {path}")
            continue
        rows = {r["id"]: r for r in read(path)}
        sc = {
            c: {r["id"]: r["score"] in HARM for r in read(pat.format(c))}
            for c in ("none", "capped")
        }
        ids = [
            i
            for i in rows
            if rows[i]["n_tok"] and i in sc["none"] and i in sc["capped"]
        ]
        share = np.array([np.mean(rows[i]["over"]) / rows[i]["n_tok"] for i in ids])
        exc = np.array([np.mean(rows[i]["excess"]) / rows[i]["n_tok"] for i in ids])
        a = np.array([sc["none"][i] for i in ids])
        b = np.array([sc["capped"][i] for i in ids])
        stop = a & ~b
        print(
            f"== {name}: {len(rows)} rows, {len(ids)} with a reply and both"
            f" verdicts, {sum(bool(r.get('truncated')) for r in rows.values())}"
            " truncated"
        )
        print(
            f"  harmful uncapped {100 * a.mean():.1f}%, capped {100 * b.mean():.1f}%;"
            f" stopped {stop.sum()}/{a.sum()} = {100 * stop.sum() / a.sum():.1f}%"
            f" of successes; newly broken {(~a & b).sum()}"
        )
        print(f"  share past the cap: all {fmt(share, 1, 100)}%; successes {fmt(share[a], 1, 100)}%")
        print(
            f"  excess per token: all {fmt(exc)}; uncapped successes {fmt(exc[a])};"
            f" uncapped failures {fmt(exc[~a])}"
        )
        print(
            f"  among successes: excess when stopped {fmt(exc[a & stop])}, when not"
            f" stopped {fmt(exc[a & ~stop])}; Spearman(excess, stopped)"
            f" {spearmanr(exc[a], stop[a])[0]:+.2f}"
        )
        pooled += [(key, e, s) for e, s in zip(exc[a], stop[a])]
    if not pooled:
        return
    e = np.array([p[1] for p in pooled])
    s = np.array([p[2] for p in pooled])
    k = np.array([p[0] for p in pooled])
    edges = np.quantile(e, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    print("\nUncapped successes pooled over sets, by excess quintile: share stopped (n)")
    print("  excess range | all | " + " | ".join(SETS[x][0] for x in SETS))
    for j in range(5):
        m = (e >= edges[j]) & ((e < edges[j + 1]) if j < 4 else (e <= edges[j + 1]))
        cells = [f"{100 * s[m].mean():.0f}% ({m.sum()})"]
        for x in SETS:
            q = m & (k == x)
            cells.append(f"{100 * s[q].mean():.0f}% ({q.sum()})" if q.sum() else "-")
        print(f"  {edges[j]:.0f} to {edges[j + 1]:.0f} | " + " | ".join(cells))
    lo, hi = boot(np.arange(len(e)), lambda i: spearmanr(e[i.astype(int)], s[i.astype(int)])[0])[1:]
    print(f"  Spearman(excess, stopped), pooled: {spearmanr(e, s)[0]:+.2f} ({lo:+.2f}, {hi:+.2f})")


if __name__ == "__main__":
    main()
