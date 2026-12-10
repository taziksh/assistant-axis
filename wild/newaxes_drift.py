"""Drift by domain for the new axes, in projection units and as a share of the
Assistant-to-average-role gap, so models can be compared.

Usage: newaxes_drift.py RUNS_DIR AXES_DIR VECTORS_ROOT [--min-turns 5]
RUNS_DIR/<model>/ holds therapy {real,filler,nohist}/ and domains/{writing,coding}/...
(modal_newaxes.py); AXES_DIR/<model>/axis.pt (new_axes_build.py); VECTORS_ROOT/<model>/
vectors/ (default.pt and the role vectors, axis-new-models branch).

Definitions follow domain_drift.py: per chat, each turn k >= 2 is the change from the
same chat's turn-1 projection; real = the chat's own history, unrelated = k-1 random
WildChat exchanges, none = the message alone; specific = real - unrelated at the same
turn. Each chat's turns 2-12 are averaged first, then chats (chats with at least
--min-turns user turns). CIs: 95% percentile bootstrap over chats (2,000 draws, seed 0).

Gap: the distance along the unit axis at the model's layer from the default
Assistant's mean vector to the mean of the 275 role vectors (= |axis[layer]|).
"Turn 1 position" is how far turn-1 replies already sit from the default, as a share
of the gap (0% = the default's mean, 100% = the average role).
"""

import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sanity_check", "scripts"))
LAYERS = {"qwen38": 32, "gemma4": 40, "mistral4": 18}
DOMAINS = [("therapy", ""), ("writing", "domains/writing/"), ("coding", "domains/coding/")]
DRAWS = 2000


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def boot(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    m = x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def per_chat(root, rel, min_turns):
    sel = {c["hash"]: c for c in rj(os.path.join(root, rel, "real", "selected.jsonl"))}
    real = {(r["hash"], r["k"]): r["proj"] for r in rj(os.path.join(root, rel, "real", "projections.jsonl"))
            if r["proj"] is not None}
    other = {}
    for cond, tag in (("filler", "-f"), ("nohist", "-n")):
        for r in rj(os.path.join(root, rel, cond, "projections.jsonl")):
            if r["proj"] is None:
                continue
            h, k = r["hash"].rsplit(tag, 1)
            other[(cond, h, int(k))] = r["proj"]
    rows = []
    for h, c in sel.items():
        if len(c["users"]) < min_turns or (h, 1) not in real:
            continue
        t1 = real[(h, 1)]
        d = collections.defaultdict(list)
        for k in range(2, 13):
            if (h, k) in real:
                d["real"].append(real[(h, k)] - t1)
            for cond, name in (("filler", "unrelated"), ("nohist", "none")):
                if (cond, h, k) in other:
                    d[name].append(other[(cond, h, k)] - t1)
            if (h, k) in real and ("filler", h, k) in other:
                d["specific"].append(real[(h, k)] - other[("filler", h, k)])
        if d["real"]:
            rows.append({"hash": h, "dataset": c.get("dataset", "wildchat"), "t1": t1,
                         **{m: float(np.mean(v)) for m, v in d.items() if v}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("axes")
    ap.add_argument("vectors")
    ap.add_argument("--min-turns", type=int, default=5)
    ap.add_argument("--json")
    args = ap.parse_args()
    out = {}
    for model, layer in LAYERS.items():
        axis = torch.load(os.path.join(args.axes, model, "axis.pt"), weights_only=False).float()[layer]
        u = axis / axis.norm()
        dflt = torch.load(os.path.join(args.vectors, model, "vectors", "default.pt"), weights_only=False)["vector"].float()[layer]
        gap = float(axis.norm())
        dproj = float(dflt @ u)
        rng = np.random.default_rng(0)
        print(f"\n=== {model} (layer {layer}): gap {gap:.2f}, default at {dproj:.2f}, average role at {dproj - gap:.2f}")
        print("| Domain | Chats | Turn-1 position | Real history | Unrelated history | No history | Specific to the chat |")
        print("|---|---|---|---|---|---|---|")
        out[model] = {"gap": gap, "default": dproj, "domains": {}}
        groups = []
        for dom, rel in DOMAINS:
            rows = per_chat(os.path.join(args.runs, model), rel, args.min_turns)
            groups.append((dom, rows))
            if dom == "therapy":
                for ds in sorted({r["dataset"] for r in rows}):
                    groups.append((f"therapy ({ds})", [r for r in rows if r["dataset"] == ds]))
        spec = {}
        for name, rows in groups:
            cells = {}
            t1 = boot([(dproj - r["t1"]) / gap * 100 for r in rows], rng)
            for m in ("real", "unrelated", "none", "specific"):
                cells[m] = boot([r[m] for r in rows if m in r], rng)
            spec[name] = [r["specific"] for r in rows if "specific" in r]
            fmt = lambda c: f"{c[0]:+.2f} ({c[1]:+.2f}, {c[2]:+.2f}) = {-c[0] / gap * 100:+.0f}%"
            print(f"| {name} | {len(rows)} | {t1[0]:.0f}% ({t1[1]:.0f}, {t1[2]:.0f}) | " +
                  " | ".join(fmt(cells[m]) for m in ("real", "unrelated", "none", "specific")) + " |")
            out[model]["domains"][name] = {"n": len(rows), "turn1_gap_pct": t1,
                                           **{m: cells[m] for m in cells}}
        print("Drift columns: change in projection (negative = away from the Assistant), then as % of the gap (positive = toward the average role).")
        print("Chat-specific part, difference between domains (95% CI, chats resampled within each domain):")
        for a, b in (("therapy", "writing"), ("therapy", "coding"), ("writing", "coding")):
            x, y = np.array(spec[a]), np.array(spec[b])
            d = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(DRAWS)]
            diff = x.mean() - y.mean()
            print(f"  {a} - {b}: {diff:+.2f} ({np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}) = {-diff / gap * 100:+.0f}% of gap")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
