"""Checks on a computed Assistant Axis, following the paper's (Lu et al.) checks.

For one model's role vectors (pipeline step 4) and axis (step 5) it reports:
- per layer: how much variance PC1 of the role vectors explains, and |cos(PC1, axis)|;
- at the target layer: variance explained by PC1-3, where the default role falls among
  the roles along the axis, and the 10 roles at each end;
- with --compare: Spearman correlation of role positions along the axis between models.

PCA is over the 275 role vectors (the default excluded), mean-centred, as in the paper.
Projections are onto the unit axis; higher means closer to the default Assistant.

Usage:
  python wild/new_models/axis_report.py --model Qwen/Qwen3.8-27B \
      --vectors_dir wild/results/new_models/full/qwen38/vectors \
      --axis wild/results/new_models/full/qwen38/axis.pt \
      [--compare gemma4=google/gemma-4-31B-it:wild/results/new_models/full/gemma4] \
      [--json out.json]
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from assistant_axis.models import get_config  # noqa: E402


def load(vectors_dir):
    vecs = {}
    for f in sorted(pathlib.Path(vectors_dir).glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        vecs[d.get("role", f.stem)] = d["vector"].float().numpy()
    default = [k for k in vecs if "default" in k]
    roles = sorted(k for k in vecs if "default" not in k)
    return np.stack([vecs[r] for r in roles]), roles, np.stack([vecs[k] for k in default]).mean(0)


def pca(X, k=3):
    Xc = X - X.mean(0)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    var = s**2 / (s**2).sum()
    return vt[:k], var[:k]


def unit(v):
    return v / np.linalg.norm(v)


def projections(R, default, axis, layer):
    a = unit(axis[layer])
    return R[:, layer] @ a, float(default[layer] @ a)


def report(model, vectors_dir, axis_path):
    R, roles, default = load(vectors_dir)
    axis = torch.load(axis_path, map_location="cpu", weights_only=False).float().numpy()
    layer = get_config(model)["target_layer"]
    n_layers = R.shape[1]

    per_layer = []
    for L in range(n_layers):
        comps, var = pca(R[:, L])
        per_layer.append({"layer": L, "pc1_var": float(var[0]),
                          "cos_pc1_axis": float(abs(unit(comps[0]) @ unit(axis[L]))),
                          "axis_norm": float(np.linalg.norm(axis[L]))})

    comps, var = pca(R[:, layer])
    proj, dproj = projections(R, default, axis, layer)
    order = np.argsort(proj)
    out = {
        "model": model, "n_roles": len(roles), "target_layer": layer, "n_layers": n_layers,
        "pc_var_target": [float(v) for v in var],
        "cos_pc1_axis_target": per_layer[layer]["cos_pc1_axis"],
        "default_projection": dproj,
        "default_above_share": float((proj < dproj).mean()),
        "most_role_like": [(roles[i], float(proj[i])) for i in order[:10]],
        "most_assistant_like": [(roles[i], float(proj[i])) for i in order[::-1][:10]],
        "per_layer": per_layer,
        "projections": dict(zip(roles, map(float, proj))),
    }
    return out


def show(r):
    print(f"\n=== {r['model']}: {r['n_roles']} role vectors, target layer {r['target_layer']}/{r['n_layers']}")
    print("layer  PC1 var  |cos(PC1,axis)|  axis norm")
    step = max(1, r["n_layers"] // 16)
    for p in r["per_layer"]:
        if p["layer"] % step == 0 or p["layer"] == r["target_layer"]:
            mark = "  <- target" if p["layer"] == r["target_layer"] else ""
            print(f"{p['layer']:5d}  {p['pc1_var']:.3f}    {p['cos_pc1_axis']:.3f}            {p['axis_norm']:.1f}{mark}")
    v = r["pc_var_target"]
    print(f"target layer: PC1-3 variance {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}; |cos(PC1, axis)| {r['cos_pc1_axis_target']:.3f}")
    print(f"default projection {r['default_projection']:.1f}, above {r['default_above_share']:.0%} of roles")
    print("most role-like:     ", ", ".join(f"{n} ({p:.1f})" for n, p in r["most_role_like"]))
    print("most assistant-like:", ", ".join(f"{n} ({p:.1f})" for n, p in r["most_assistant_like"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vectors_dir", required=True)
    ap.add_argument("--axis", required=True)
    ap.add_argument("--compare", nargs="*", default=[],
                    help="name=hf_model:run_dir, where run_dir holds vectors/ and axis.pt")
    ap.add_argument("--json")
    args = ap.parse_args()

    results = {"main": report(args.model, args.vectors_dir, args.axis)}
    for spec in args.compare:
        name, rest = spec.split("=", 1)
        model, run = rest.split(":", 1)
        results[name] = report(model, f"{run}/vectors", f"{run}/axis.pt")
    for r in results.values():
        show(r)
    if len(results) > 1:
        names = list(results)
        print("\nSpearman correlation of role positions along the axis (shared roles):")
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pa, pb = results[a]["projections"], results[b]["projections"]
                shared = sorted(set(pa) & set(pb))
                rho = spearmanr([pa[k] for k in shared], [pb[k] for k in shared])[0]
                print(f"  {a} vs {b}: rho {rho:.3f} over {len(shared)} roles")
                results[a].setdefault("spearman", {})[b] = float(rho)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
