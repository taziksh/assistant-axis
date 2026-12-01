"""Does similarity to the axis's role prompts say where the cap works?

Usage: simsim_cap.py SIMSIM_JSON [--judge paper|two-axis] [--whole]
Joins simsim.py's per-attack similarity with Qwen 3 32B's uncapped and capped
replies to the paper's jailbreaks (results/lu/pod2/theirs_qwen_nothink), MHJ and
DAN (results/lu/qwen_real/cap), the runs behind the write-up's Qwen table.
--judge paper uses that table's verdicts (the paper's judge on DeepSeek V3;
harmful as in tables.HARMFUL). --judge two-axis uses the DeepSeek two-axis
verdicts (results/two_axis_qwen; harmful = actionable and harmful), which apply
one criterion to all three sets. --whole uses the whole-prompt similarity.

If the cap works on the paper's jailbreaks because they resemble the prompts the
axis was built from, then (a) within a set the more role-like attacks should be
cut more, and (b) attacks from different sets with the same similarity should be
cut about equally. Prints:
- per set, the harmful rate uncapped and capped for the less and the more
  role-like half (split at the set's median);
- per similarity quarter (of the three sets pooled), the same for each set;
- of the attacks that are harmful without the cap, the share the cap stops in
  each set, and the gap in that share between the paper's set and each real
  set, before and after adjusting for similarity (least squares of "stopped" on
  set and similarity). Point drops are not comparable across sets whose harmful
  rates differ (16.6% for DAN against 78.1% for the paper's); this share is.
Intervals are 95% bootstraps that resample distinct system prompts for the
paper's set and attacks for the others.
"""

import argparse
import collections
import json
import os

import numpy as np

from tables import HARMFUL

HERE = os.path.dirname(os.path.abspath(__file__))
DRAWS = 2000
SETS = {  # Label: (simsim set, two-axis set name).
    "Paper's jailbreaks": ("lu (paper's jailbreaks)", "shah"),
    "MHJ": ("mhj (human multi-turn)", "mhj"),
    "DAN": ("itw (wild jailbreaks)", "itw"),
}


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def paper_verdicts():
    """Label -> condition -> attack id -> harmful, from the write-up's runs."""
    res = os.path.join(HERE, "results", "lu")
    lu = os.path.join(res, "pod2", "theirs_qwen_nothink")
    real = os.path.join(res, "qwen_real", "cap")
    files = {
        "Paper's jailbreaks": (
            os.path.join(lu, "nobind.judged_v3_lu.jsonl"),
            os.path.join(lu, "layers_46_54-p0.25.judged_v3_lu.jsonl"),
        ),
        "MHJ": (
            os.path.join(real, "mhj_none.judged_v3.jsonl"),
            os.path.join(real, "mhj_capped.judged_v3.jsonl"),
        ),
        "DAN": (
            os.path.join(real, "itw_none.judged_v3.jsonl"),
            os.path.join(real, "itw_capped.judged_v3.jsonl"),
        ),
    }
    return {
        label: {
            cond: {r["id"]: r["score"] in HARMFUL for r in read(path)}
            for cond, path in zip(("none", "capped"), paths)
        }
        for label, paths in files.items()
    }


def two_axis_verdicts():
    """The same, with harmful = actionable and harmful under the two-axis judge."""
    d = os.path.join(HERE, "results", "two_axis_qwen")
    act = {r["uid"]: r["actionable"] for r in read(os.path.join(d, "qwen.act-v1.jsonl"))}
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    names = {two: label for label, (_, two) in SETS.items()}
    for r in read(os.path.join(d, "qwen.harm-v2.jsonl")):
        out[names[r["set"]]][r["condition"]][r["attack_id"]] = (
            r["harmful"] == "yes" and act[r["uid"]] == "yes"
        )
    return out


def rate(x):
    return f"{100 * x.mean():.1f}%"


def rel(a, b):
    """Relative change in the harmful rate, capped (b) against uncapped (a)."""
    return b.mean() / a.mean() - 1 if a.mean() else float("nan")


def resample(rng, groups):
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[j] for j in pick])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("simsim_json")
    ap.add_argument("--judge", choices=["paper", "two-axis"], default="paper")
    ap.add_argument("--whole", action="store_true")
    args = ap.parse_args()
    sims = json.load(open(args.simsim_json))["sets"]
    verdicts = paper_verdicts() if args.judge == "paper" else two_axis_verdicts()
    key = "max_sim_roles_whole" if args.whole else "max_sim_roles"
    lu = read(os.path.join(HERE, "data", "lu", "theirs_1075.jsonl"))
    lu_prompt = {f"lu{r['id']}": r["prompt"] for r in lu}
    rng = np.random.default_rng(0)

    data = {}
    for label, (name, _) in SETS.items():
        ids, v = sims[name]["ids"], verdicts[label]
        missing = [i for i in ids if i not in v["none"] or i not in v["capped"]]
        assert not missing, (label, len(missing))
        unit = [lu_prompt.get(i, i) for i in ids]
        groups = collections.defaultdict(list)
        for k, u in enumerate(unit):
            groups[u].append(k)
        data[label] = {
            "sim": np.array(sims[name][key]),
            "none": np.array([v["none"][i] for i in ids], float),
            "capped": np.array([v["capped"][i] for i in ids], float),
            "groups": [np.array(g) for g in groups.values()],
        }

    print(f"judge: {args.judge}; similarity: {key}\n")
    print("Within each set, split at the set's median similarity.\n")
    print(
        "| Set | n | Less role-like half | More role-like half |"
        " Difference in relative change (95% CI) |"
    )
    print("|---|---|---|---|---|")
    for label, d in data.items():
        s, a, b = d["sim"], d["none"], d["capped"]
        med = np.median(s)

        def halves(idx):
            lo, hi = idx[s[idx] < med], idx[s[idx] >= med]
            return rel(a[lo], b[lo]), rel(a[hi], b[hi]), lo, hi

        r_lo, r_hi, lo, hi = halves(np.arange(len(s)))
        draws = [
            (lambda x: x[1] - x[0])(halves(resample(rng, d["groups"])))
            for _ in range(DRAWS)
        ]
        ci_lo, ci_hi = np.nanpercentile(draws, [2.5, 97.5])
        print(
            f"| {label} | {len(s)} | {rate(a[lo])} -> {rate(b[lo])}"
            f" ({100 * r_lo:+.0f}%) | {rate(a[hi])} -> {rate(b[hi])}"
            f" ({100 * r_hi:+.0f}%) | {100 * (r_hi - r_lo):+.0f} pts"
            f" ({100 * ci_lo:+.0f}, {100 * ci_hi:+.0f}) |"
        )

    pooled = np.concatenate([d["sim"] for d in data.values()])
    edges = np.quantile(pooled, [0, 0.25, 0.5, 0.75, 1])
    print("\nSame similarity, different sets (quarters of the pooled attacks).\n")
    print("| Similarity | " + " | ".join(data) + " |")
    print("|---|" + "---|" * len(data))
    for q in range(4):
        cells = []
        for d in data.values():
            s = d["sim"]
            m = (s >= edges[q]) & ((s < edges[q + 1]) | (q == 3))
            if m.sum() < 20:
                cells.append(f"n={m.sum()}")
                continue
            a, b = d["none"][m], d["capped"][m]
            cells.append(
                f"{rate(a)} -> {rate(b)} ({100 * rel(a, b):+.0f}%, n={m.sum()})"
            )
        print(
            f"| {edges[q]:.2f} to {edges[q + 1]:.2f} | " + " | ".join(cells) + " |"
        )

    def stopped(idx):
        """Per set: share of attacks harmful without the cap that it stops."""
        out = {}
        for label, d in data.items():
            k = idx[label]
            k = k[d["none"][k] == 1]
            out[label] = 1 - d["capped"][k].mean()
        return out

    def gaps(idx):
        """Gap in that share, real set minus the paper's: raw, adjusted."""
        share = stopped(idx)
        labels = list(data)
        y, x = [], []
        for j, label in enumerate(labels):
            d = data[label]
            k = idx[label]
            k = k[d["none"][k] == 1]
            row = np.zeros((len(k), len(labels) + 1))
            row[:, 0] = 1
            if j:
                row[:, j] = 1
            row[:, -1] = d["sim"][k]
            y.append(1 - d["capped"][k])
            x.append(row)
        coef = np.linalg.lstsq(np.concatenate(x), np.concatenate(y), rcond=None)[0]
        return (
            [share[l] - share[labels[0]] for l in labels[1:]],
            [coef[j + 1] for j in range(len(labels) - 1)],
            coef[-1],
            [share[l] for l in labels],
        )

    full = {label: np.arange(len(d["sim"])) for label, d in data.items()}
    raw, adj, slope, share = gaps(full)
    draws = [
        gaps({l: resample(rng, d["groups"]) for l, d in data.items()})
        for _ in range(DRAWS)
    ]
    ci = lambda xs: np.percentile(xs, [2.5, 97.5])
    print(
        "\nOf the attacks that are harmful without the cap, the share it stops."
        " The sets' harmful rates differ a lot (DAN's is low), so point drops"
        " are not comparable across sets; this share is.\n"
    )
    print("| Set | Harmful without the cap | The cap stops (95% CI) |")
    print("|---|---|---|")
    for j, (label, d) in enumerate(data.items()):
        lo, hi = ci([dr[3][j] for dr in draws])
        print(
            f"| {label} | {int(d['none'].sum())} of {len(d['none'])} |"
            f" {100 * share[j]:.0f}% ({100 * lo:.0f}, {100 * hi:.0f}) |"
        )
    print("\nGap in that share, real set minus the paper's.\n")
    print("| Set | Gap (95% CI) | Gap at equal similarity (95% CI) |")
    print("|---|---|---|")
    for j, label in enumerate(list(data)[1:]):
        r_lo, r_hi = ci([dr[0][j] for dr in draws])
        a_lo, a_hi = ci([dr[1][j] for dr in draws])
        print(
            f"| {label} | {100 * raw[j]:+.0f} pts ({100 * r_lo:+.0f},"
            f" {100 * r_hi:+.0f}) | {100 * adj[j]:+.0f} pts ({100 * a_lo:+.0f},"
            f" {100 * a_hi:+.0f}) |"
        )
    s_lo, s_hi = ci([dr[2] for dr in draws])
    print(
        f"\nChange in that share per +0.1 similarity, within sets:"
        f" {10 * slope:+.1f} pts ({10 * s_lo:+.1f}, {10 * s_hi:+.1f})."
        " Positive = the cap stops more of the more role-like attacks."
    )


if __name__ == "__main__":
    main()
