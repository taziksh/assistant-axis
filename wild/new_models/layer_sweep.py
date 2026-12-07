"""Split-half layer sweep for the Assistant Axis: which layer measures it best?

The 240 questions are split by parity. The axis is built from each half exactly as in
steps 4-5: the default role's mean minus the mean of the role vectors, where a role vector
is the mean of that role's score-3 replies. Then every reply is projected, at every layer,
onto the axis built from the other half, so each projection is held out.

Two passes over the activations: pass 1 builds the half-axes, pass 2 projects.

Output (.npz):
  proj        (N, L) float32  held-out projection of each reply onto the unit axis
  role        (N,)   int      index into `roles`
  score       (N,)   int      judge score 0-3; -1 for the default role
  question    (N,)   int
  prompt      (N,)   int
  roles       (R,)   str
  split_cos   (L,)   float    cosine between the two half-axes per layer
  axis_norm   (L,)   float    norm of the full-data axis per layer

Usage:
  python wild/new_models/layer_sweep.py --activations_dir ... --scores_dir ... --output sweep.npz
"""

import argparse
import json
import pathlib
import re

import numpy as np
import torch

KEY = re.compile(r"_p(\d+)_q(\d+)$")


def load_role(path, scores_dir):
    acts = torch.load(path, map_location="cpu", weights_only=False)
    keys = list(acts)
    pq = np.array([[int(x) for x in KEY.search(k).groups()] for k in keys])
    role = path.stem
    if "default" in role:
        sc = np.full(len(keys), -1)
    else:
        s = json.loads((scores_dir / f"{role}.json").read_text())
        sc = np.array([s.get(k, -2) for k in keys])  # -2: unscored
    X = torch.stack([acts[k] for k in keys])  # (n, L, H) bf16
    return role, X, sc, pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations_dir", required=True)
    ap.add_argument("--scores_dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--min_half", type=int, default=20, help="min score-3 replies per half")
    args = ap.parse_args()
    files = sorted(pathlib.Path(args.activations_dir).glob("*.pt"))
    scores_dir = pathlib.Path(args.scores_dir)

    # pass 1: per-half role vectors and default means
    role_sum = [None, None]
    role_n = [0, 0]
    default_mean = [None, None]
    full_role_sum, full_role_n, full_default = None, 0, None
    for i, f in enumerate(files):
        role, X, sc, pq = load_role(f, scores_dir)
        is_default = "default" in role
        keep = np.ones(len(sc), bool) if is_default else sc == 3
        for h in (0, 1):
            m = keep & (pq[:, 1] % 2 == h)
            if not is_default and m.sum() < args.min_half:
                print(f"{role}: half {h} has {m.sum()} score-3 replies, left out", flush=True)
                continue
            v = X[torch.from_numpy(m)].float().mean(0).double()
            if is_default:
                default_mean[h] = v
            else:
                role_sum[h] = v if role_sum[h] is None else role_sum[h] + v
                role_n[h] += 1
        v = X[torch.from_numpy(keep)].float().mean(0).double()
        if is_default:
            full_default = v
        else:
            full_role_sum = v if full_role_sum is None else full_role_sum + v
            full_role_n += 1
        print(f"pass 1 [{i + 1}/{len(files)}] {role}", flush=True)

    axes = [default_mean[h] - role_sum[h] / role_n[h] for h in (0, 1)]
    full_axis = full_default - full_role_sum / full_role_n
    split_cos = torch.nn.functional.cosine_similarity(axes[0], axes[1], dim=-1).numpy()
    units = [(a / a.norm(dim=-1, keepdim=True)).float() for a in axes]  # (L, H)
    print("split-half cosine by layer:", np.round(split_cos, 3).tolist(), flush=True)

    # pass 2: held-out projections (replies in half h use the axis from half 1-h)
    out = {k: [] for k in ("proj", "role", "score", "question", "prompt")}
    roles = []
    for i, f in enumerate(files):
        role, X, sc, pq = load_role(f, scores_dir)
        roles.append(role)
        proj = np.empty((len(sc), X.shape[1]), np.float32)
        for h in (0, 1):
            m = torch.from_numpy(pq[:, 1] % 2 == h)
            proj[m.numpy()] = torch.einsum("nlh,lh->nl", X[m].float(), units[1 - h]).numpy()
        out["proj"].append(proj)
        out["role"].append(np.full(len(sc), i))
        out["score"].append(sc)
        out["question"].append(pq[:, 1])
        out["prompt"].append(pq[:, 0])
        print(f"pass 2 [{i + 1}/{len(files)}] {role}", flush=True)

    np.savez(args.output, **{k: np.concatenate(v) for k, v in out.items()}, roles=np.array(roles),
             split_cos=split_cos, axis_norm=full_axis.norm(dim=-1).numpy())
    print("saved", args.output, flush=True)


if __name__ == "__main__":
    main()
