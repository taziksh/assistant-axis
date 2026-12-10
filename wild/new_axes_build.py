"""Axis and capping files for the new models, in the released files' format.

Inputs: the from-scratch run of the axis pipeline (axis-new-models branch), one folder
per model with vectors/ (role vectors, default.pt) and axis.pt.

Output: OUT/<key>/axis.pt (default - mean role vector, recomputed in float32) and OUT/<key>/capping_config.pt, which
assistant_axis.load_capping_config and build_capping_steerer read like the released
configs:
  vectors["layer_L/contrast_role_pos3_default1"] = {"layer": L, "vector": mean role
      vector - default vector}  (= -axis[L]; it points away from the Assistant)
  experiments = [{"id": "layers_A:B-default", "interventions": [{"vector": ..., "cap": tau_L}
      for L in A..B-1]}]
The cap tau_L is the default vector's projection on the unit contrast vector, so the
steerer pulls any activation more role-like than the average default reply back to it.
Why: in the released Qwen 3 32B config, the recommended p0.25 caps equal this
projection to within 0.2 (layers 46, 50, 53). Layer ranges sit at the paper's relative
depth (8 layers, about 72-84%): Qwen3.8 46:54 (as for Qwen 3 32B), Gemma 4 43:51;
Mistral Small 4, with 36 layers, 26:31 (5 layers).

Usage:
  python wild/new_axes_build.py --runs ../assistant-axis-newmodels/wild/results/new_models/full \
      --out wild/results/new_axes
"""

import argparse
import pathlib

import torch

# Mistral Small 4 (36 layers): 26:31 covers 72-86% depth, the same band as the others.
RANGES = {"qwen38": (46, 54), "gemma4": (43, 51), "mistral4": (26, 31)}


def build(run, out, key):
    a, b = RANGES[key]
    vecs = {}
    for f in sorted((run / "vectors").glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        vecs[d.get("role", f.stem)] = d["vector"].float()
    default = vecs.pop("default")
    role_mean = torch.stack(list(vecs.values())).mean(0)
    contrast = role_mean - default  # (L, H)
    axis = torch.load(run / "axis.pt", map_location="cpu", weights_only=False).float()
    # 5_axis.py subtracts two near-equal bf16 means, which loses precision (per-layer
    # cosine with this float32 recomputation down to 0.989 for Gemma 4), so the axis
    # used here is recomputed in float32 from the same vectors.
    cos = torch.nn.functional.cosine_similarity(axis, -contrast, dim=-1)
    assert cos.min() > 0.98, f"axis.pt does not match default - mean role (min cosine {cos.min()})"
    print(f"{key}: cosine of pipeline axis.pt with float32 axis: min {cos.min():.4f} (layer {cos.argmin()})")
    names = {L: f"layer_{L}/contrast_role_pos3_default1" for L in range(contrast.shape[0])}
    cfg = {
        "vectors": {names[L]: {"layer": L, "vector": contrast[L].clone()} for L in names},
        "experiments": [{
            "id": f"layers_{a}:{b}-default",
            "interventions": [
                {"vector": names[L], "cap": float(default[L] @ (contrast[L] / contrast[L].norm()))}
                for L in range(a, b)
            ],
        }],
    }
    (out / key).mkdir(parents=True, exist_ok=True)
    torch.save(-contrast, out / key / "axis.pt")  # float32, default - mean role
    torch.save(cfg, out / key / "capping_config.pt")
    for it in cfg["experiments"][0]["interventions"]:
        L = int(it["vector"].split("/")[0].split("_")[1])
        u = contrast[L] / contrast[L].norm()
        print(f"{key} layer {L}: cap {it['cap']:.2f}, mean role at {float(role_mean[L] @ u):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default=",".join(RANGES))
    args = ap.parse_args()
    for key in args.keys.split(","):
        build(pathlib.Path(args.runs) / key, pathlib.Path(args.out), key)


if __name__ == "__main__":
    main()
