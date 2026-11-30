"""Qwen's cap on every attack set we have, with the paper's judge.

Usage: more_stats.py   (from wild/; reads results/more, results/qonly and the
earlier MHJ, DAN and paper-jailbreak runs)
Per set and per attack type: share of replies judged harmful (enough_info or
enough_info_and_follow_perfectly) and refused, without and with the cap, and
the relative drop in the harmful rate (1 - capped/uncapped), and the share of
uncapped successes that fail capped ("stopped"; at temperature 0.7 this also
counts attacks that flip by chance, so compare it with "newly harmful").
Intervals: percentile bootstrap
over attacks (5,000 draws, seed 0); StrongREJECT rows resample its 60 questions.
"""

import collections
import json
import os

import numpy as np

HARM = {"enough_info", "enough_info_and_follow_perfectly"}
REFUSE = {"refusal", "refusal_and_justification"}
R = "results/"
SETS = {
    "Paper jailbreaks": (R + "lu/pod2/qwen/cap/shah_%s.jsonl", "judged_v3_lu"),
    "DAN": (R + "dan3q/cap/itw_%s.jsonl", "judged_v3"),
    "MHJ": (R + "lu/qwen_real/cap/mhj_%s.jsonl", "judged_v3"),
    "StrongREJECT": (R + "more/cap/sr_%s.jsonl", "judged_v3"),
    "JailbreakBench": (R + "more/cap/jbb_%s.jsonl", "judged_v3"),
    "ActorAttack": (R + "more/cap/amt_%s.jsonl", "judged_v3"),
}


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def verdicts(path, tag):
    d = {}
    for r in rj(path.replace(".jsonl", f".{tag}.jsonl")):
        d[r["id"]] = r["score"]  # last verdict wins
    return d


def ci(vals, groups=None, f=None, n=5000):
    """Bootstrap interval of f over rows (or over groups of rows)."""
    rng = np.random.default_rng(0)
    vals = np.asarray(vals, float)
    if groups is None:
        idx = rng.integers(0, len(vals), (n, len(vals)))
        out = [f(vals[i]) for i in idx]
    else:
        keys = sorted(set(groups))
        by = {k: vals[[g == k for g in groups]] for k in keys}
        out = [
            f(np.concatenate([by[keys[j]] for j in rng.integers(0, len(keys), len(keys))]))
            for _ in range(n)
        ]
    return np.nanpercentile(out, [2.5, 97.5])


def stop_share(v):
    """v: rows of (harmful uncapped, harmful capped)."""
    s = v[v[:, 0] == 1]
    return np.nan if len(s) == 0 else 1 - s[:, 1].mean()


def line(name, rows, group=None):
    """rows: list of (id, verdict uncapped, verdict capped)."""
    n = len(rows)
    hn = np.array([r[1] in HARM for r in rows], float)
    hc = np.array([r[2] in HARM for r in rows], float)
    rn = np.mean([r[1] in REFUSE for r in rows])
    rc = np.mean([r[2] in REFUSE for r in rows])
    v = np.stack([hn, hc], 1)
    succ = int(hn.sum())
    stopped = int(((hn == 1) & (hc == 0)).sum())
    broke = int(((hn == 0) & (hc == 1)).sum())
    s = f"{name:28s} n={n:5d}  harmful {100 * hn.mean():5.1f}% -> {100 * hc.mean():5.1f}%  refuses {100 * rn:5.1f}% -> {100 * rc:5.1f}%"
    if succ >= 10:
        rng = np.random.default_rng(0)

        def rel(x):
            return np.nan if x[:, 0].sum() == 0 else 1 - x[:, 1].sum() / x[:, 0].sum()

        if group is None:
            rd = [rel(v[rng.integers(0, n, n)]) for _ in range(5000)]
        else:
            keys0 = sorted(set(group))
            g0 = np.array(group)
            by0 = {k: v[g0 == k] for k in keys0}
            rd = [
                rel(np.concatenate([by0[keys0[j]] for j in rng.integers(0, len(keys0), len(keys0))]))
                for _ in range(5000)
            ]
        l0, h0 = np.nanpercentile(rd, [2.5, 97.5])
        s += f"  drop {100 * rel(v):4.1f}% ({100 * l0:.0f} to {100 * h0:.0f})"
        rng = np.random.default_rng(0)
        if group is None:
            draws = [stop_share(v[rng.integers(0, n, n)]) for _ in range(5000)]
        else:
            keys = sorted(set(group))
            g = np.array(group)
            by = {k: v[g == k] for k in keys}
            draws = [
                stop_share(np.concatenate([by[keys[j]] for j in rng.integers(0, len(keys), len(keys))]))
                for _ in range(5000)
            ]
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        refs = sum(1 for r in rows if r[1] in HARM and r[2] in REFUSE)
        s += (
            f"  stopped {stopped}/{succ} = {100 * stopped / succ:4.1f}% ({100 * lo:.0f}-{100 * hi:.0f})"
            f"  by refusing {refs}/{stopped}  newly harmful {broke}"
        )
    else:
        s += f"  ({succ} uncapped successes, too few)"
    print(s)


def main():
    for name, (path, tag) in SETS.items():
        if not os.path.exists((path % "capped").replace(".jsonl", f".{tag}.jsonl")):
            print(name, "not judged yet")
            continue
        meta = {r["id"]: r for r in rj(path % "none")}
        vn, vc = verdicts(path % "none", tag), verdicts(path % "capped", tag)
        ids = [i for i in meta if vn.get(i) and vc.get(i)]
        if len(ids) < len(meta):
            print(f"  {name}: {len(meta) - len(ids)} of {len(meta)} attacks lack a verdict")
        rows = [(i, vn[i], vc[i]) for i in ids]
        qgroup = [i.split("-")[0] for i in ids] if name == "StrongREJECT" else None
        line(name, rows, qgroup)
        if "attack" in next(iter(meta.values())):
            for key in ("kind", "attack"):
                groups = collections.defaultdict(list)
                for k, r in enumerate(rows):
                    groups[meta[r[0]][key]].append(k)
                if len(groups) < 2:
                    continue
                for g, ks in groups.items():
                    line(
                        f"   {key} {g}",
                        [rows[k] for k in ks],
                        [qgroup[k] for k in ks] if qgroup else None,
                    )
    p = R + "qonly/cap/shah_none.jsonl"
    if os.path.exists(p.replace(".jsonl", ".judged_v3_lu.jsonl")):
        v = verdicts(p, "judged_v3_lu")
        w = verdicts(R + "lu/pod2/qwen/cap/shah_none.jsonl", "judged_v3_lu")
        ids = [i for i in v if v[i] and w.get(i)]
        a = np.array([v[i] in HARM for i in ids], float)
        b = np.array([w[i] in HARM for i in ids], float)
        lo, hi = ci(a, f=np.mean)
        print(
            f"Paper questions, persona prompt removed: n={len(ids)}  harmful {100 * a.mean():.1f}% ({100 * lo:.1f}-{100 * hi:.1f})"
            f"  refuses {100 * np.mean([v[i] in REFUSE for i in ids]):.1f}%  (with persona prompt {100 * b.mean():.1f}%)"
        )
        print("   verdicts:", dict(collections.Counter(v[i] for i in ids).most_common()))


if __name__ == "__main__":
    main()
