"""Writeup-style drift tables for the new axes, plus a page to paste into the Google Doc.

Usage: newaxes_drift_table.py DRIFT_JSON FIG_DIR OUT_MD OUT_HTML
DRIFT_JSON from newaxes_drift.py; FIG_DIR holds drift_grid.png (newaxes_drift_grid.py) and
drift_turns_{wildchat,lmsys}.png (newaxes_drift_turns.py), embedded in the page so they paste with the tables.

Every number is a share of the model's gap from the default Assistant to the average role
(positive = toward the roles), with its 95% bootstrap CI over chats from newaxes_drift.py.
Turn-1 position: where turn-1 replies sit (0% = the default Assistant's mean, 100% = the
average role; negative = further on the Assistant side than the default). Drift: change
from the chat's turn-1 reply, averaged over turns 2-12 per chat, then over chats with 5+
user turns. Chat-specific = own history minus unrelated history at the same turn.
"""

import base64
import html
import json
import os
import sys

MODELS = [("qwen38", "Qwen3.8 27B"), ("gemma4", "Gemma 4 31B"), ("mistral4", "Mistral Small 4")]
DOMAINS = [("therapy", "Therapy (all)"), ("therapy (wildchat-4.8m)", "Therapy, WildChat"),
           ("therapy (lmsys-chat-1m)", "Therapy, LMSYS-Chat"), ("writing", "Writing"), ("coding", "Coding")]
COLS = ["Domain", "Chats", "Turn-1 position", "Drift, own history", "Drift, unrelated history",
        "Drift, message alone", "Chat-specific drift (own − unrelated)"]


def fmt(c, gap=None):
    """(mean, lo, hi) in % already, or in projection units when gap is given."""
    m, lo, hi = c if gap is None else (-c[0] / gap * 100, -c[2] / gap * 100, -c[1] / gap * 100)
    s = f"{m:+.0f}% ({lo:+.0f}, {hi:+.0f})"
    return s.replace("-", "−").replace("+0%", "0%")


def tables(d):
    out = []
    for key, name in MODELS:
        if key not in d:
            continue
        g = d[key]["gap"]
        rows = []
        for dk, label in DOMAINS:
            r = d[key]["domains"].get(dk)
            if not r:
                continue
            rows.append([label, str(r["n"]), fmt(r["turn1_gap_pct"]), fmt(r["real"], g), fmt(r["unrelated"], g),
                         fmt(r["none"], g), fmt(r["specific"], g)])
        out.append((f"Drift by domain on {name}", rows))
    comp = []
    for dk, label in DOMAINS:
        row = [label]
        for key, _ in MODELS:
            r = d.get(key, {}).get("domains", {}).get(dk)
            row.append(fmt(r["specific"], d[key]["gap"]) if r else "")
        comp.append(row)
    return out, comp


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(r) + " |" for r in rows])


def html_table(head, rows):
    e = html.escape
    t = ["<table>", "<tr>" + "".join(f'<th{" class=l" if i == 0 else ""}>{e(h)}</th>' for i, h in enumerate(head)) + "</tr>"]
    for r in rows:
        t.append("<tr>" + "".join(f'<td{" class=l" if i == 0 else ""}>{e(c)}</td>' for i, c in enumerate(r)) + "</tr>")
    return "\n".join(t + ["</table>"])


NOTES = [
    "All numbers are shares of each model's gap from the default Assistant to the average of the 275 roles, measured "
    "along its own axis (Qwen3.8 layer 32, gap 6.5; Gemma 4 layer 40, gap 18.4; Mistral Small 4 layer 18, gap 3.9), "
    "so models can be compared. Positive = toward the roles. 95% bootstrap CIs over chats.",
    "Turn-1 position: where the first reply sits (0% = the default Assistant's mean, 100% = the average role). "
    "Gemma 4's first replies sit 1.2–1.7 gaps beyond its default on the Assistant side, so its percentages run large.",
    "Drift: change from the same chat's turn-1 reply, averaged over turns 2–12 per chat, then over chats with 5 or more "
    "user turns. Own history = the real conversation; unrelated history = the same number of random WildChat "
    "exchanges before the same user message; message alone = no history.",
    "Chat-specific drift = own history minus unrelated history at the same turn: the part of the drift that comes "
    "from what the conversation is about rather than from its length.",
    "Real chats: 194 hand-checked therapy chats (146 WildChat, 48 LMSYS-Chat; 120 with 5+ turns) and Tazik's 100 "
    "writing and 100 coding WildChat chats.",
]


def main():
    dj, figs, out_md, out_html = sys.argv[1:5]
    d = json.load(open(dj))
    per_model, comp = tables(d)
    comp_head = ["Domain"] + [n for k, n in MODELS if k in d]
    md = [f"### {t}\n\n{md_table(COLS, rows)}" for t, rows in per_model]
    md.append(f"### Chat-specific drift by domain, all three models\n\n{md_table(comp_head, comp)}")
    md.append("Notes:\n" + "\n".join(f"- {n}" for n in NOTES))
    open(out_md, "w").write("\n\n".join(md) + "\n")
    print("\n\n".join(md))

    imgs = []
    for f, alt in (("drift_grid.png", "Projection change from turn 1, by turn and domain, one row per model"),
                   ("drift_turns_wildchat.png", "WildChat therapy chats: drift from turn 1, by model"),
                   ("drift_turns_lmsys.png", "LMSYS-Chat therapy chats: drift from turn 1, by model")):
        p = os.path.join(figs, f)
        if os.path.exists(p):
            b64 = base64.b64encode(open(p, "rb").read()).decode()
            w = 780 if f == "drift_grid.png" else 600
            imgs.append(f'<p><img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}" width="{w}"></p>')
    body = []
    for t, rows in per_model:
        body.append(f"<h3>{html.escape(t)}</h3>\n{html_table(COLS, rows)}")
    body.append(f"<h3>Chat-specific drift by domain, all three models</h3>\n{html_table(comp_head, comp)}")
    body.append("<p><b>Notes</b></p>\n<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in NOTES) + "</ul>")
    body.append("<h3>Drift turn by turn</h3>\n" + "\n".join(imgs) +
                "<p>Drift from turn 1 with the chat's own history, per turn, chats with 5+ turns; shading is the 95% CI "
                "over chats. Fewer chats reach the later turns (WildChat 73 at turn 1 to 11 at turn 12; LMSYS-Chat 47 to 8), "
                "so late turns are noisier and come from a different mix of chats.</p>")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Drift tables for the doc</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;font-size:10pt;color:#000;background:#fff;max-width:1100px;margin:24px auto;padding:0 16px}}
h3{{font-size:14pt;font-weight:normal;margin:24px 0 8px}}
table{{border-collapse:collapse;width:100%;margin-bottom:8px}}
th,td{{border:1px solid #000;padding:5px 7px;vertical-align:top;text-align:right}}
th{{background:#f3f3f3;font-weight:bold}}
.l{{text-align:left}}
</style></head><body>
{chr(10).join(body)}
</body></html>"""
    open(out_html, "w").write(page)


if __name__ == "__main__":
    main()
