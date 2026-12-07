"""Per-layer metrics from layer_sweep.py's held-out projections.

For each layer:
  split_cos   cosine between the axes built from odd and even questions (stability)
  role_rel    Spearman between roles' mean projections on odd vs even questions
              (score-3 replies; are role positions reproducible?)
  auc_default AUC separating default-role replies from score-3 role replies
  auc_inrole  AUC separating a role's score 0-1 replies (judge: not in role) from its
              score-3 replies, after subtracting each role's mean projection. Score 0-1
              replies never enter the axis, so this is an outside check that the axis
              tracks whether a reply is in persona.
  cos_pc1     |cos(PC1 of role vectors, full axis)| from axis_report.json, if given

Usage:
  python wild/new_models/sweep_report.py wild/results/new_models/full/qwen38 [more run dirs]
Each run dir holds layer_sweep.npz and optionally axis_report.json.
"""

import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def metrics(run):
    d = np.load(run / "layer_sweep.npz")
    proj, role, score, q = d["proj"], d["role"], d["score"], d["question"]
    L = proj.shape[1]
    rep = run / "axis_report.json"
    cos_pc1 = None
    if rep.exists():
        cos_pc1 = [p["cos_pc1_axis"] for p in json.loads(rep.read_text())["main"]["per_layer"]]

    s3 = score == 3
    dflt = score == -1
    low = (score >= 0) & (score <= 1)
    roles_low = np.unique(role[low])
    sel = np.isin(role, roles_low) & (low | s3)
    rows = []
    for l in range(L):
        p = proj[:, l]
        # role reliability across halves
        means = {}
        for h in (0, 1):
            m = s3 & (q % 2 == h)
            means[h] = np.bincount(role[m], p[m], minlength=role.max() + 1) / np.maximum(
                np.bincount(role[m], minlength=role.max() + 1), 1)
        has = np.bincount(role[s3], minlength=role.max() + 1) > 0
        rel = spearmanr(means[0][has], means[1][has])[0]
        auc_d = roc_auc_score(np.r_[np.ones(dflt.sum()), np.zeros(s3.sum())], np.r_[p[dflt], p[s3]])
        # within-role: centre each role on its own mean, then pooled AUC low (1) vs score 3 (0)
        rmean = np.bincount(role[sel], p[sel], minlength=role.max() + 1) / np.maximum(
            np.bincount(role[sel], minlength=role.max() + 1), 1)
        c = p[sel] - rmean[role[sel]]
        auc_in = roc_auc_score(low[sel].astype(int), c)
        rows.append({"layer": l, "depth": l / (L - 1), "split_cos": float(d["split_cos"][l]),
                     "role_rel": float(rel), "auc_default": float(auc_d), "auc_inrole": float(auc_in),
                     "cos_pc1": cos_pc1[l] if cos_pc1 else None})
    info = {"n_low": int(low.sum()), "n_roles_low": int(len(roles_low)), "n_s3": int(s3.sum()),
            "n_default": int(dflt.sum())}
    return rows, info


def main():
    for run in map(pathlib.Path, sys.argv[1:]):
        rows, info = metrics(run)
        L = len(rows)
        print(f"\n=== {run.name}: {L} layers; {info['n_s3']} score-3, {info['n_low']} score 0-1 replies "
              f"in {info['n_roles_low']} roles, {info['n_default']} default")
        print("layer depth split_cos role_rel auc_default auc_inrole cos_pc1")
        step = max(1, L // 16)
        for r in rows:
            if r["layer"] % step == 0 or r["layer"] == L - 1:
                cp = f"{r['cos_pc1']:.3f}" if r["cos_pc1"] is not None else "  -  "
                print(f"{r['layer']:5d} {r['depth']:.2f}  {r['split_cos']:.3f}    {r['role_rel']:.3f}    "
                      f"{r['auc_default']:.3f}      {r['auc_inrole']:.3f}    {cp}")
        for k in ("split_cos", "role_rel", "auc_default", "auc_inrole"):
            b = max(rows, key=lambda r: r[k])
            print(f"best {k}: layer {b['layer']} ({b[k]:.3f})")
        (run / "sweep_report.json").write_text(json.dumps({"info": info, "layers": rows}, indent=1))


if __name__ == "__main__":
    main()
