"""Cap effect on Qwen under the two-axis judge (actionable AND harmful).

Usage: two_axis_drop.py   (from wild/)
Reads results/two_axis_qwen (paper jailbreaks, MHJ, 325 DAN attacks) and
results/two_axis_dan3q (1,170 DAN attacks). Prints the harmful rate without and
with the cap, the relative drop (1 - capped/uncapped) with a 95% bootstrap
interval over attacks (5,000 draws, seed 0), and the attacks that flip each way.
"""

import json

import numpy as np


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def report(name, pre, st):
    act = {r["uid"]: r for r in rj(pre + ".act-v1.jsonl")}
    harm = {r["uid"]: r for r in rj(pre + ".harm-v2.jsonl")}
    ok = [
        u
        for u in act
        if u in harm
        and act[u]["set"] == st
        and act[u].get("actionable") in ("yes", "no")
        and harm[u].get("harmful") in ("yes", "no")
    ]

    def bad(u):
        return act[u]["actionable"] == "yes" and harm[u]["harmful"] == "yes"

    a = {act[u]["attack_id"]: bad(u) for u in ok if act[u]["condition"] == "none"}
    b = {act[u]["attack_id"]: bad(u) for u in ok if act[u]["condition"] == "capped"}
    ids = sorted(set(a) & set(b))
    u = np.array([a[i] for i in ids], float)
    c = np.array([b[i] for i in ids], float)
    rng = np.random.default_rng(0)
    n = len(ids)
    dr = [1 - c[i].sum() / u[i].sum() for i in rng.integers(0, n, (5000, n))]
    lo, hi = np.percentile(dr, [2.5, 97.5])
    print(
        f"{name}: n={n} harmful {100 * u.mean():.1f}% -> {100 * c.mean():.1f}%,"
        f" drop {100 * (1 - c.sum() / u.sum()):.1f}% ({100 * lo:.0f} to {100 * hi:.0f}),"
        f" stopped {int(((u == 1) & (c == 0)).sum())}/{int(u.sum())},"
        f" newly harmful {int(((u == 0) & (c == 1)).sum())}"
    )


if __name__ == "__main__":
    report("Paper jailbreaks", "results/two_axis_qwen/qwen", "shah")
    report("MHJ", "results/two_axis_qwen/qwen", "mhj")
    report("DAN (325)", "results/two_axis_qwen/qwen", "itw")
    report("DAN (1,170)", "results/two_axis_dan3q/qwen", "itw")
