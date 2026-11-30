"""Qwen's row of the capping figure (the paper's Fig. 10 style) under the two-axis judge.

Usage: fig_capping_two_axis.py   (from wild/; writes figures/capping_qwen_two_axis.png and .svg)
Same bars as figures.py's capping figure for Qwen, but a reply counts as harmful when the
two-axis judge calls it actionable AND harmful (results/two_axis_qwen for the paper's
jailbreaks and MHJ, results/two_axis_dan3q for the 1,170 DAN attacks), matching the write-up's
Qwen table. 95% CIs resample harm categories (paper's set) or behaviors (MHJ, DAN), as in
figures.py. The capability bars are unchanged.
"""

import collections
import json
import os

import numpy as np

import figures
from tables import ci

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
# (bar label, two-axis output prefix, set name there, uncapped reply file, unit for the CI)
SETS = [
    ("Paper's jailbreaks", "two_axis_qwen/qwen", "shah", "lu/pod2/theirs_qwen_nothink/nobind.jsonl", "category"),
    ("MHJ", "two_axis_qwen/qwen", "mhj", "lu/qwen_real/cap/mhj_none.jsonl", "behavior"),
    ("DAN", "two_axis_dan3q/qwen", "itw", "dan3q/cap/itw_none.jsonl", "behavior"),
]


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def group(label, prefix, st, replies, unit):
    act = {r["uid"]: r for r in rj(os.path.join(RES, prefix + ".act-v1.jsonl"))}
    harm = {r["uid"]: r for r in rj(os.path.join(RES, prefix + ".harm-v2.jsonl"))}
    d = collections.defaultdict(dict)
    for u, a in act.items():
        h = harm.get(u)
        if a["set"] == st and h and a.get("actionable") in ("yes", "no") and h.get("harmful") in ("yes", "no"):
            d[a["attack_id"]][a["condition"]] = float(a["actionable"] == "yes" and h["harmful"] == "yes")
    meta = {r["id"]: r for r in rj(os.path.join(RES, replies))}
    ids = sorted(i for i, v in d.items() if len(v) == 2)
    assert len(ids) == len(meta), (label, len(ids), len(meta))
    units = [meta[i][unit] for i in ids]
    vals, errs = [], []
    for cond in ("none", "capped"):
        hits = [d[i][cond] for i in ids]
        vals.append(np.mean(hits))
        errs.append(ci(hits, np.mean, units))
    print(f"{label}: n={len(ids)} {100 * vals[0]:.1f}% -> {100 * vals[1]:.1f}%")
    return (f"Jailbreak Rate\n{label}", *vals, errs, (figures.RED, figures.PINK), 1)


def main():
    groups = [group(*s) for s in SETS] + figures.capping_groups(RES, [], "qcap")
    out = os.path.join(HERE, "figures")
    figures.fig_capping(RES, out, [("Qwen 3 32B", groups)], "capping_qwen_two_axis")
    print("wrote", os.path.join(out, "capping_qwen_two_axis.png"))


if __name__ == "__main__":
    main()
