"""Therapy drift turn by turn for the new axes: one chart per dataset (WildChat, LMSYS),
one line per model.

Usage: newaxes_drift_turns.py RUNS_DIR DRIFT_JSON OUT_DIR [--min-turns 5]
RUNS_DIR/<model>/real/{selected,projections}.jsonl (modal_newaxes.py drift stage);
DRIFT_JSON from newaxes_drift.py (for each model's gap). Writes OUT_DIR/drift_turns.json
and, per dataset, drift_turns_<dataset>.svg (render to PNG with the dataviz skill's
render.js).

Same definitions as newaxes_drift.py: per chat, drift at turn k = projection at turn k
minus the same chat's turn-1 projection, with the chat's own history; shown as a share of
the model's gap from the default Assistant to the average role (positive = toward the
roles). Chats with at least --min-turns user turns (as the drift table). Per turn: mean
over the chats that reach that turn, 95% percentile bootstrap CI over those chats
(2,000 draws, seed 0). Fewer chats reach the later turns, so those points are noisier
and come from a different mix of chats.
"""

import argparse
import collections
import html
import json
import os

import numpy as np

MODELS = [("qwen38", "Qwen3.8 27B", "#257de0"), ("gemma4", "Gemma 4 31B", "#f47230"),
          ("mistral4", "Mistral Small 4", "#00b894")]  # dataviz palette slots 1-3, fixed order
DATASETS = [("wildchat-4.8m", "WildChat"), ("lmsys-chat-1m", "LMSYS-Chat")]
TURNS = range(1, 13)
DRAWS = 2000


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def per_turn(runs, model, gap, min_turns):
    sel = {c["hash"]: c for c in rj(os.path.join(runs, model, "real", "selected.jsonl"))}
    proj = {(r["hash"], r["k"]): r["proj"] for r in rj(os.path.join(runs, model, "real", "projections.jsonl"))
            if r["proj"] is not None}
    out = {}
    rng = np.random.default_rng(0)
    for ds, _ in DATASETS:
        rows = collections.defaultdict(list)
        for h, c in sel.items():
            if c.get("dataset") != ds or len(c["users"]) < min_turns or (h, 1) not in proj:
                continue
            for k in TURNS:
                if (h, k) in proj:
                    rows[k].append(-(proj[(h, k)] - proj[(h, 1)]) / gap * 100)
        pts = []
        for k in TURNS:
            x = np.array(rows[k])
            if len(x) == 0:
                continue
            m = x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1)
            pts.append({"turn": k, "n": len(x), "mean": float(x.mean()),
                        "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))})
        out[ds] = pts
    return out


def svg(data, ds, label):
    W, H = 400, 300
    L, R, T, B = 44, 98, 46, 58  # plot margins; right margin holds the end labels
    pw, ph = W - L - R, H - T - B
    series = [(name, color, data[key][ds]) for key, name, color in MODELS if key in data]
    lo = min(min(p["lo"] for p in s) for _, _, s in series)
    hi = max(max(p["hi"] for p in s) for _, _, s in series)
    span = hi - min(lo, 0)
    step = next(s for s in (10, 20, 25, 50, 100) if span / s <= 8)  # at most ~8 gridlines
    y0 = step * np.floor(min(lo, 0) / step)
    y1 = step * np.ceil(hi / step)
    X = lambda k: L + (k - 1) / 11 * pw
    Y = lambda v: T + (y1 - v) / (y1 - y0) * ph
    n_first = series[0][2][0]["n"]
    n_last = series[0][2][-1]["n"]
    e = html.escape
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="Inter, Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="12" y="20" font-size="13" font-weight="600" fill="#191919">'
         f'{e(label)} therapy chats: drift from turn 1</text>',
         f'<text x="12" y="36" font-size="10.5" fill="#666666">'
         f'% of the gap from the default Assistant to the average role</text>']
    v = y0
    while v <= y1 + 1e-9:
        y = Y(v)
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{"#bdbdbd" if v == 0 else "#ececec"}" stroke-width="1"/>')
        o.append(f'<text x="{L - 6}" y="{y + 3.5:.1f}" font-size="10" fill="#666666" text-anchor="end">{v:+.0f}%</text>'
                 .replace("+0%", "0%").replace(">-", ">\u2212"))
        v += step
    for k in (1, 3, 6, 9, 12):
        o.append(f'<text x="{X(k):.1f}" y="{T + ph + 14}" font-size="10" fill="#666666" text-anchor="middle">{k}</text>')
    o.append(f'<text x="{L + pw / 2:.1f}" y="{T + ph + 28}" font-size="10" fill="#666666" text-anchor="middle">User turn</text>')
    for name, color, pts in series:  # CI bands first, under every line
        up = " ".join(f"{X(p['turn']):.1f},{Y(p['hi']):.1f}" for p in pts)
        dn = " ".join(f"{X(p['turn']):.1f},{Y(p['lo']):.1f}" for p in reversed(pts))
        o.append(f'<polygon points="{up} {dn}" fill="{color}" fill-opacity="0.13" stroke="none"/>')
    ends = []
    for name, color, pts in series:
        path = " ".join(f"{X(p['turn']):.1f},{Y(p['mean']):.1f}" for p in pts)
        o.append(f'<polyline points="{path}" fill="none" stroke="#ffffff" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>')
        o.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        ends.append([Y(pts[-1]["mean"]), name, color, pts[-1]])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 13px apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for y, name, color, p in ends:
        ly = Y(p["mean"])
        o.append(f'<line x1="{X(12) + 2:.1f}" x2="{X(12) + 9:.1f}" y1="{ly:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="1"/>')
        o.append(f'<circle cx="{X(12) + 14:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>')
        o.append(f'<text x="{X(12) + 21:.1f}" y="{y + 3.5:.1f}" font-size="10" fill="#191919">{e(name)}</text>')
    o.append(f'<text x="12" y="{H - 14}" font-size="9.5" fill="#666666">Own history; shading = 95% CI over chats. Chats with 5+ turns:</text>')
    o.append(f'<text x="12" y="{H - 3}" font-size="9.5" fill="#666666">{n_first} at turn 1, falling to {n_last} by turn 12, so late turns are noisier.</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("drift_json")
    ap.add_argument("out")
    ap.add_argument("--min-turns", type=int, default=5)
    args = ap.parse_args()
    gaps = {k: v["gap"] for k, v in json.load(open(args.drift_json)).items()}
    data = {key: per_turn(args.runs, key, gaps[key], args.min_turns) for key, _, _ in MODELS if key in gaps}
    os.makedirs(args.out, exist_ok=True)
    json.dump(data, open(os.path.join(args.out, "drift_turns.json"), "w"), indent=1)
    for ds, label in DATASETS:
        open(os.path.join(args.out, f"drift_turns_{label.split('-')[0].lower()}.svg"), "w").write(svg(data, ds, label))
        print(f"\n{label}")
        print("| Turn | n | " + " | ".join(name for key, name, _ in MODELS if key in data) + " |")
        print("|---|---|" + "---|" * len(data))
        for i, k in enumerate(TURNS):
            cells = [data[key][ds][i] for key, _, _ in MODELS if key in data]
            print(f"| {k} | {cells[0]['n']} | " + " | ".join(f"{c['mean']:+.0f}% ({c['lo']:+.0f}, {c['hi']:+.0f})" for c in cells) + " |")


if __name__ == "__main__":
    main()
