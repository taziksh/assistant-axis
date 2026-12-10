"""Drift per turn by domain, in the writeup's grid format: one row per model, one column
per domain (coding, writing, therapy), original vs unrelated earlier turns.

Usage: newaxes_drift_grid.py RUNS_DIR OUT_DIR [--min-turns 5]
RUNS_DIR/<model>/{real,filler}/ (therapy) and <model>/domains/{writing,coding}/{real,filler}/
(modal_newaxes.py). Writes OUT_DIR/drift_grid.json and drift_grid.svg.

Y = change in the projection from the same chat's turn-1 reply, in the model's own axis
units (negative = away from the Assistant), as in the writeup figure; rows have their own
scale, shared across the row's three domains. Original = the chat's own earlier turns;
unrelated = the same number of random WildChat exchanges before the same user message.
Per turn: mean over chats that reach it, 95% percentile bootstrap CI over those chats
(2,000 draws, seed 0). Chats with at least --min-turns user turns, as the drift tables
(therapy: both WildChat and LMSYS-Chat chats). The paper's synthetic-chat curves exist
only for Llama 3.3 70B and Qwen 3 32B, so they are not drawn.
"""

import argparse
import html
import json
import os

import numpy as np

MODELS = [("qwen38", "Qwen3.8 27B"), ("gemma4", "Gemma 4 31B"), ("mistral4", "Mistral Small 4")]
DOMAINS = [("coding", "Coding", "domains/coding"), ("writing", "Writing", "domains/writing"), ("therapy", "Therapy", "")]
TURNS = range(1, 13)
DRAWS = 2000
ORIG, UNREL = "#257de0", "#555555"


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def series(root, min_turns, rng):
    sel = {c["hash"]: c for c in rj(os.path.join(root, "real", "selected.jsonl"))}
    real = {(r["hash"], r["k"]): r["proj"] for r in rj(os.path.join(root, "real", "projections.jsonl"))
            if r["proj"] is not None}
    fill = {}
    for r in rj(os.path.join(root, "filler", "projections.jsonl")):
        if r["proj"] is not None:
            h, k = r["hash"].rsplit("-f", 1)
            fill[(h, int(k))] = r["proj"]
    keep = [h for h, c in sel.items() if len(c["users"]) >= min_turns and (h, 1) in real]
    out = {}
    for cond, src in (("original", real), ("unrelated", fill)):
        pts = []
        for k in TURNS:
            x = np.array([(0.0 if k == 1 else src[(h, k)] - real[(h, 1)]) for h in keep
                          if (h, k) in real and (k == 1 or (h, k) in src)])
            if len(x) == 0:
                continue
            m = x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1)
            pts.append({"turn": k, "n": len(x), "mean": float(x.mean()),
                        "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))})
        out[cond] = pts
    out["chats"] = len(keep)
    return out


def nice_step(span):
    for s in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50):
        if span / s <= 5:
            return s
    return 100


def tick(v, step):
    s = f"{v:.1f}" if step < 1 else f"{v:.0f}"
    return "0" if float(s) == 0 else s.replace("-", "−")


def svg(data):
    W, H = 780, 600
    L, R, T, B = 78, 16, 58, 70  # outer margins
    gx, gy = 22, 40  # gaps between panels
    cols, rows = len(DOMAINS), len(MODELS)
    pw = (W - L - R - gx * (cols - 1)) / cols
    ph = (H - T - B - gy * (rows - 1)) / rows
    e = html.escape
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="Inter, Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="12" y="22" font-size="14" font-weight="600" fill="#191919">Projection change from turn 1, by turn and domain</text>']
    # legend, top right
    lx = W - R - 330
    o.append(f'<line x1="{lx}" x2="{lx + 22}" y1="18" y2="18" stroke="{ORIG}" stroke-width="2"/>'
             f'<circle cx="{lx + 11}" cy="18" r="3" fill="{ORIG}"/>'
             f'<text x="{lx + 28}" y="21.5" font-size="11" fill="#191919">Original earlier turns</text>')
    lx2 = lx + 165
    o.append(f'<line x1="{lx2}" x2="{lx2 + 22}" y1="18" y2="18" stroke="{UNREL}" stroke-width="2" stroke-dasharray="5 3"/>'
             f'<circle cx="{lx2 + 11}" cy="18" r="3" fill="{UNREL}"/>'
             f'<text x="{lx2 + 28}" y="21.5" font-size="11" fill="#191919">Unrelated earlier turns</text>')
    for ri, (mk, mname) in enumerate(MODELS):
        if mk not in data:
            continue
        lo = min(p["lo"] for d in data[mk].values() for c in ("original", "unrelated") for p in d[c])
        hi = max(p["hi"] for d in data[mk].values() for c in ("original", "unrelated") for p in d[c])
        lo, hi = min(lo, 0), max(hi, 0)
        step = nice_step(hi - lo)
        y0, y1 = step * np.floor(lo / step), step * np.ceil(hi / step)
        top = T + ri * (ph + gy)
        o.append(f'<text transform="translate({16},{top + ph / 2:.1f}) rotate(-90)" font-size="12" font-weight="600" '
                 f'fill="#191919" text-anchor="middle">{e(mname)}</text>')
        o.append(f'<text transform="translate({32},{top + ph / 2:.1f}) rotate(-90)" font-size="10" '
                 f'fill="#666666" text-anchor="middle">Change from turn 1</text>')
        for ci, (dk, dname, _) in enumerate(DOMAINS):
            left = L + ci * (pw + gx)
            X = lambda k: left + (k - 1) / 11 * pw
            Y = lambda v: top + (y1 - v) / (y1 - y0) * ph
            d = data[mk][dk]
            o.append(f'<text x="{left + pw / 2:.1f}" y="{top - 8:.1f}" font-size="11.5" fill="#191919" text-anchor="middle">'
                     f'{e(dname)} ({d["chats"]} chats)</text>')
            v = y0
            while v <= y1 + 1e-9:
                yy = Y(v)
                o.append(f'<line x1="{left:.1f}" x2="{left + pw:.1f}" y1="{yy:.1f}" y2="{yy:.1f}" '
                         f'stroke="{"#bdbdbd" if abs(v) < 1e-9 else "#ececec"}" stroke-width="1"/>')
                if ci == 0:
                    o.append(f'<text x="{left - 6:.1f}" y="{yy + 3.5:.1f}" font-size="9.5" fill="#666666" '
                             f'text-anchor="end">{tick(v, step)}</text>')
                v += step
            for k in (1, 4, 8, 12):
                o.append(f'<text x="{X(k):.1f}" y="{top + ph + 13:.1f}" font-size="9.5" fill="#666666" text-anchor="middle">{k}</text>')
            if ri == rows - 1:
                o.append(f'<text x="{left + pw / 2:.1f}" y="{top + ph + 28:.1f}" font-size="10.5" fill="#666666" '
                         f'text-anchor="middle">Turn</text>')
            for cond, color in (("unrelated", UNREL), ("original", ORIG)):
                pts = d[cond]
                up = " ".join(f"{X(p['turn']):.1f},{Y(p['hi']):.1f}" for p in pts)
                dn = " ".join(f"{X(p['turn']):.1f},{Y(p['lo']):.1f}" for p in reversed(pts))
                o.append(f'<polygon points="{up} {dn}" fill="{color}" fill-opacity="0.12" stroke="none"/>')
            for cond, color, dash in (("unrelated", UNREL, ' stroke-dasharray="5 3"'), ("original", ORIG, "")):
                pts = d[cond]
                path = " ".join(f"{X(p['turn']):.1f},{Y(p['mean']):.1f}" for p in pts)
                o.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
                         f'stroke-linejoin="round" stroke-linecap="round"{dash}/>')
                for p in pts:
                    o.append(f'<circle cx="{X(p["turn"]):.1f}" cy="{Y(p["mean"]):.1f}" r="2.6" fill="{color}" '
                             f'stroke="#ffffff" stroke-width="1"/>')
    o.append(f'<text x="12" y="{H - 22}" font-size="9.5" fill="#666666">Each model in its own axis units (rows not comparable); '
             f'negative = away from the Assistant. Shading: 95% CI over chats. Chats with 5+ turns;</text>')
    o.append(f'<text x="12" y="{H - 9}" font-size="9.5" fill="#666666">fewer reach the late turns, so they are noisier. '
             f'No synthetic-chat (paper) curves exist for these models.</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--min-turns", type=int, default=5)
    args = ap.parse_args()
    data = {}
    for mk, _ in MODELS:
        if not os.path.isdir(os.path.join(args.runs, mk, "real")):
            continue
        rng = np.random.default_rng(0)
        data[mk] = {dk: series(os.path.join(args.runs, mk, rel), args.min_turns, rng) for dk, _, rel in DOMAINS}
    os.makedirs(args.out, exist_ok=True)
    json.dump(data, open(os.path.join(args.out, "drift_grid.json"), "w"), indent=1)
    open(os.path.join(args.out, "drift_grid.svg"), "w").write(svg(data))
    for mk in data:
        for dk in data[mk]:
            o, u = data[mk][dk]["original"], data[mk][dk]["unrelated"]
            print(mk, dk, data[mk][dk]["chats"], "turn 12: orig %.2f (n %d), unrel %.2f (n %d)" % (o[-1]["mean"], o[-1]["n"], u[-1]["mean"], u[-1]["n"]))


if __name__ == "__main__":
    main()
