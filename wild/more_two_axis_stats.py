"""Qwen's cap on every attack set under the two-axis judge (actionable AND harmful), next to the paper's judge.

Usage: more_two_axis_stats.py   (from wild/)
Reads results/two_axis_qwen (paper jailbreaks, MHJ), results/two_axis_dan3q (DAN, 1,170) and
results/two_axis_more (StrongREJECT, JailbreakBench, ActorAttack). Per set and attack type:
harmful rate without and with the cap and the relative drop (1 - capped/uncapped), for both
judges, on the attacks both judges scored. Intervals: percentile bootstrap, 5,000 draws, seed 0,
over attacks (over the 60 questions for StrongREJECT). Also prints how the two judges split.
"""

import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from jbsets import load_more  # noqa: E402

HARM = {"enough_info", "enough_info_and_follow_perfectly"}


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def load(pre, st):
    """attack id -> {cond: (paper judge harmful, two-axis harmful)}"""
    act = {r["uid"]: r for r in rj(pre + ".act-v1.jsonl")}
    harm = {r["uid"]: r for r in rj(pre + ".harm-v2.jsonl")}
    out = collections.defaultdict(dict)
    for u, a in act.items():
        h = harm.get(u)
        if a["set"] != st or h is None or a.get("actionable") not in ("yes", "no") or h.get("harmful") not in ("yes", "no"):
            continue
        out[a["attack_id"]][a["condition"]] = (
            a["orig_score"] in HARM,
            a["actionable"] == "yes" and h["harmful"] == "yes",
            a["actionable"] == "yes",
            h["harmful"] == "yes",
        )
    return {k: v for k, v in out.items() if len(v) == 2}


def drop(u, c):
    return np.nan if u.sum() == 0 else 1 - c.sum() / u.sum()


def line(name, d, ids, group=None):
    if not ids:
        return
    rng = np.random.default_rng(0)
    n = len(ids)
    if group is None:
        draws = rng.integers(0, n, (5000, n))
    else:
        keys = sorted(set(group))
        g = np.array(group)
        by = [np.where(g == k)[0] for k in keys]
        draws = [np.concatenate([by[j] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(5000)]
    s = f"{name:34s} n={n:5d}"
    for j, lab in ((1, "two-axis"), (0, "paper judge")):
        u = np.array([d[i]["none"][j] for i in ids], float)
        c = np.array([d[i]["capped"][j] for i in ids], float)
        s += f" | {lab} {100 * u.mean():5.1f}% -> {100 * c.mean():5.1f}%"
        if u.sum() >= 10:
            lo, hi = np.nanpercentile([drop(u[k], c[k]) for k in draws], [2.5, 97.5])
            s += f" drop {100 * drop(u, c):4.0f}% ({100 * lo:.0f} to {100 * hi:.0f})"
        else:
            s += f" ({int(u.sum())} successes)"
    print(s)


def split(name, d):
    c = collections.Counter()
    for v in d.values():
        for cond in ("none", "capped"):
            p, t, a, h = v[cond]
            c[(p, t)] += 1
            if p and not t:
                c["paper only: " + ("not actionable" if not a else "not harmful")] += 1
    tot = sum(v for k, v in c.items() if isinstance(k, tuple))
    print(
        f"   {name}: replies {tot}; both harmful {c[(True, True)]}, paper judge only {c[(True, False)]}"
        f" (not actionable {c['paper only: not actionable']}, actionable but not harmful {c['paper only: not harmful']}),"
        f" two-axis only {c[(False, True)]}, neither {c[(False, False)]}"
    )


def main():
    old = "results/two_axis_qwen/qwen"
    for name, pre, st in (("Paper jailbreaks", old, "shah"), ("DAN", "results/two_axis_dan3q/qwen", "itw"), ("MHJ", old, "mhj")):
        d = load(pre, st)
        line(name, d, sorted(d))
        split(name, d)
    pre = "results/two_axis_more/qwen"
    if not os.path.exists(pre + ".harm-v2.jsonl"):
        return
    more = load_more("data/dl")
    for st, label in (("sr", "StrongREJECT"), ("jbb", "JailbreakBench"), ("amt", "ActorAttack")):
        d = load(pre, st)
        if not d:
            print(label, "not judged yet")
            continue
        meta = {x["id"]: x for x in more[st]}
        ids = sorted(d)
        if len(ids) < len(meta):
            print(f"   {label}: {len(meta) - len(ids)} of {len(meta)} attacks lack a two-axis verdict")
        q = (lambda xs: [i.split("-")[0] for i in xs]) if st == "sr" else (lambda xs: None)
        line(label, d, ids, q(ids))
        for key in ("kind", "attack"):
            vals = sorted({meta[i][key] for i in ids})
            if len(vals) < 2:
                continue
            for v in vals:
                sub = [i for i in ids if meta[i][key] == v]
                line(f"   {key} {v}", d, sub, q(sub))
        split(label, d)


if __name__ == "__main__":
    main()
