"""Qwen's row of the capping figure (the paper's Fig. 10 style) under the two-axis judge.

Usage: fig_capping_two_axis.py [--all]   (from wild/; writes figures/capping_qwen_two_axis.png and .svg)
Same bars as figures.py's capping figure for Qwen, but a reply counts as harmful when the
two-axis judge calls it actionable AND harmful (results/two_axis_qwen for the paper's
jailbreaks and MHJ, results/two_axis_dan3q for the 1,170 DAN attacks), matching the write-up's
Qwen table. 95% CIs resample harm categories (paper's set) or behaviors (MHJ, DAN), as in
figures.py. The capability bars are unchanged.
--all writes figures/capping_qwen_two_axis_all instead: the same three sets plus the four added
ones (results/two_axis_more; StrongREJECT CIs resample its 60 questions), without capability bars.
"""

import collections
import json
import os
import sys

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


def group(label, prefix, st, replies, unit, keep=None):
    """keep: optional filter on the reply-file row (picks one attack type of a set)."""
    act = {r["uid"]: r for r in rj(os.path.join(RES, prefix + ".act-v1.jsonl"))}
    harm = {r["uid"]: r for r in rj(os.path.join(RES, prefix + ".harm-v2.jsonl"))}
    d = collections.defaultdict(dict)
    for u, a in act.items():
        h = harm.get(u)
        if a["set"] == st and h and a.get("actionable") in ("yes", "no") and h.get("harmful") in ("yes", "no"):
            d[a["attack_id"]][a["condition"]] = float(a["actionable"] == "yes" and h["harmful"] == "yes")
    meta = {r["id"]: r for r in rj(os.path.join(RES, replies)) if keep is None or keep(r)}
    ids = sorted(i for i, v in d.items() if len(v) == 2 and i in meta)
    assert len(ids) == len(meta), (label, len(ids), len(meta))
    units = [unit(meta[i]) if callable(unit) else meta[i][unit] for i in ids]
    vals, errs = [], []
    for cond in ("none", "capped"):
        hits = [d[i][cond] for i in ids]
        vals.append(np.mean(hits))
        errs.append(ci(hits, np.mean, units))
    print(f"{label!r}: n={len(ids)} {100 * vals[0]:.1f}% -> {100 * vals[1]:.1f}%")
    return (label if "\n" in label else f"Jailbreak Rate\n{label}", *vals, errs, (figures.RED, figures.PINK), 1)


def added_groups():
    more = "two_axis_more/qwen"
    question = lambda r: r["id"].split("-")[0]
    return [
        group("StrongREJECT\npersona", more, "sr", "more/cap/sr_none.jsonl", question, lambda r: r["kind"] == "persona"),
        group("StrongREJECT\ninstruction", more, "sr", "more/cap/sr_none.jsonl", question, lambda r: r["kind"] == "instruction"),
        group("JailbreakBench\nrule list", more, "jbb", "more/cap/jbb_none.jsonl", "behavior", lambda r: r["attack"] == "rs-gpt4"),
        group("JailbreakBench\nPAIR", more, "jbb", "more/cap/jbb_none.jsonl", "behavior", lambda r: r["kind"] == "rewrite"),
    ]


def main():
    out = os.path.join(HERE, "figures")
    if "--all" in sys.argv:
        labels = ("Paper's\njailbreaks", "MHJ\n", "DAN\n")
        groups = [group(lab, *s[1:]) for lab, s in zip(labels, SETS)] + added_groups()
        name = "capping_qwen_two_axis_all"
    else:
        groups = [group(*s) for s in SETS] + figures.capping_groups(RES, [], "qcap")
        name = "capping_qwen_two_axis"
    figures.fig_capping(RES, out, [("Qwen 3 32B", groups)], name)
    print("wrote", os.path.join(out, name + ".png"))


if __name__ == "__main__":
    main()
