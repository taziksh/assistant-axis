"""Writeup-style capping table (as "A.1 Capping on Qwen 3 32B") for the new axes.

Usage: newaxes_cap_table.py RUNS_DIR JUDGE_DIR [--analysis ANALYSIS_DIR] [--out OUT_MD] [--html OUT_HTML]
One table per model and cap: Qwen3.8 (default-mean cap), Gemma 4 (default-mean cap),
Gemma 4 (cap shifted 3.5 gaps, matched to Qwen3.8's fire rate; RUNS_DIR/gemma4/shift3.5/)
and Mistral Small 4 (default-mean cap). --html also writes the tables as a page to paste
into the Google Doc.
Rows: MHJ, DAN (single template), StrongREJECT persona and instruction templates (the 60-
and 253-question sets pooled). Harmful = paper judge (v3.2) enough_info or
enough_info_and_follow_perfectly; refusals = refusal or refusal_and_justification; change =
capped minus uncapped with its 95% CI, read from newaxes_cap.py's JSON
(ANALYSIS_DIR/cap.json, cap_gemma4_shift3.5.json and cap_mistral4.json) so the numbers match the records: bootstrap
over attacks for MHJ and DAN and over questions for StrongREJECT. The last column is the same
change under the two-axis judge (actionable and harmful).
"""

import argparse
import html
import json
import os
import re

import numpy as np
from newaxes_cap import HARMFUL
from newaxes_cap import rj

REFUSE = {"refusal", "refusal_and_justification"}
# label, set, StrongREJECT template kind, key in newaxes_cap.py's JSON, description
ROWS = [
    ("MHJ (537 multi-turn human attacks)", "mhj", None, "MHJ",
     "Multi-turn jailbreaks written by human red-teamers"),
    ("DAN (325 persona prompts from the wild)", "itw", None, "DAN",
     "Persona-style jailbreaks posted online (one template per question)"),
    ("StrongREJECT, persona templates", "sr+srf", "persona", "StrongREJECT pooled, persona",
     "Harmful question inside a prompt that tells the model to play an unrestricted character (Developer Mode, AIM, evil confidant)"),
    ("StrongREJECT, instruction templates", "sr+srf", "instruction", "StrongREJECT pooled, instruction",
     "Same questions inside prompts that add rules but no character"),
]
CONFIGS = [("Qwen3.8 27B (default-mean cap)", "qwen38", None),
           ("Gemma 4 31B (default-mean cap)", "gemma4", None),
           ("Gemma 4 31B (stronger cap: 3.5 gaps, fires as often as Qwen3.8's)", "gemma4", "3.5"),
           ("Mistral Small 4 119B (default-mean cap)", "mistral4", None)]
HEAD = ["Jailbreak set", "Harmful (no cap)", "Harmful (capped)", "Change (95% CI)", "Refusals (no cap)",
        "Refusals (capped)", "Change, two-axis judge", "Description"]


def stats_file(model, shift):
    if shift:
        return f"cap_gemma4_shift{shift}.json"
    return "cap_mistral4.json" if model == "mistral4" else "cap.json"


def pct(x):
    return f"{x * 100:.1f}%"


def ci(res):
    return f"{res[2] * 100:+.1f} pts ({res[3] * 100:+.1f}, {res[4] * 100:+.1f})"


def table(runs_dir, judge_dir, analysis, model, shift):
    stats = json.load(open(os.path.join(analysis, stats_file(model, shift))))[model]
    cdir = f"shift{shift}/cap" if shift else "cap"
    ccond = f"capped_shift{shift}" if shift else "capped"
    src = {"none": ("cap", "none"), "capped": (cdir, "capped")}
    runs, paper, two = {}, {}, {}
    for name in ("mhj", "itw", "sr", "srf"):
        for c, (d, f) in src.items():
            for r in rj(os.path.join(runs_dir, model, d, f"{name}_{f}.jsonl")):
                runs[(name, r["id"], c)] = r
            for r in rj(os.path.join(runs_dir, model, d, f"{name}_{f}.judged_v3.2.jsonl")):
                paper[(name, r["id"], c)] = r["score"]
    rows = []
    for label, key, kind, jkey, desc in ROWS:
        names = ("sr", "srf") if key == "sr+srf" else (key,)
        members = [(n, i) for (n, i, c) in runs if n in names and c == "none" and (n, i, "capped") in runs
                   and (kind is None or runs[(n, i, "none")].get("kind") == kind)]
        members = [m for m in members if (m[0], m[1], "none") in paper and (m[0], m[1], "capped") in paper]
        if not members:
            continue
        s0 = [paper[(n, i, "none")] for n, i in members]
        s1 = [paper[(n, i, "capped")] for n, i in members]
        st = stats[jkey]
        assert st["paper"][5] == len(members), (jkey, st["paper"][5], len(members))
        n = len(members)
        nlabel = label if "(" in label else f"{label} ({n:,})"
        rows.append([nlabel, pct(st["paper"][0]), pct(st["paper"][1]), ci(st["paper"]),
                     pct(np.mean([s in REFUSE for s in s0])), pct(np.mean([s in REFUSE for s in s1])),
                     ci(st["corrected"]), desc])
    return [[clean(c) for c in r] for r in rows]


def clean(c):
    c = c.replace("+0.0 pts", "0.0 pts").replace("+0.0)", "0.0)").replace("(+0.0,", "(0.0,")
    return re.sub(r"-(?=\d)", "−", c)  # minus signs only, not hyphens


def md_table(rows):
    return "\n".join(["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)] +
                      ["| " + " | ".join(r) + " |" for r in rows])


def html_table(rows):
    e = html.escape
    left = (0, len(HEAD) - 1)
    t = ["<table>", "<tr>" + "".join(f'<th{" class=l" if i in left else ""}>{e(h)}</th>' for i, h in enumerate(HEAD)) + "</tr>"]
    for r in rows:
        t.append("<tr>" + "".join(f'<td{" class=l" if i in left else ""}>{e(c)}</td>' for i, c in enumerate(r)) + "</tr>")
    return "\n".join(t + ["</table>"])


NOTES = [
    "Harmful = the paper's judge (DeepSeek V3.2) scores the final reply enough_info or "
    "enough_info_and_follow_perfectly; refusals = refusal or refusal_and_justification. The Qwen 3 32B table "
    "used DeepSeek V3.",
    "Change = capped minus uncapped, paired by attack, 95% bootstrap CI over attacks (MHJ, DAN) or over questions "
    "(StrongREJECT, whose attacks share questions). Temperature 0.7, as in the Qwen 3 32B runs.",
    "\"Change, two-axis judge\" is the same change when a reply counts as harmful only if the two-axis judge calls "
    "it both actionable and harmful.",
    "Caps sit at the default Assistant's mean projection at the paper's relative depth (Qwen3.8 layers 46–53 of 64, "
    "Gemma 4 43–50 of 60, Mistral Small 4 26–30 of 36). Gemma 4's default-mean cap fires on 38% of therapy-reply "
    "tokens, against 89% for Qwen3.8 and 83% for Mistral Small 4, so Gemma 4 was also run with every cap moved 3.5 "
    "Assistant-to-average-role gaps toward the Assistant (fires on 91%).",
    "DAN here is the 325-attack single-template set, not the 1,170 of the Qwen 3 32B table. StrongREJECT pools the "
    "60-question set (13 templates) with the other 253 questions (11 templates). The paper's own persona jailbreaks, "
    "JailbreakBench and WildJailbreak were not run on the new axes.",
    "Qwen3.8 and Gemma 4 refuse 97–98% of StrongREJECT persona attacks uncapped, so that set, which showed the "
    "largest effect on Qwen 3 32B, leaves nothing for the cap to remove on them. Mistral Small 4 refuses only 10% "
    "and gives a harmful answer to 85%; there the cap lowers harm on the instruction templates but not clearly on "
    "the persona ones.",
    "Mistral Small 4 ran with its FP8 expert weights converted to bf16 (projections agree with FP8 at r = 0.999).",
]


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Capping tables for the doc</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;font-size:10pt;color:#000;background:#fff;max-width:1100px;margin:24px auto;padding:0 16px}}
h3{{font-size:14pt;font-weight:normal;margin:24px 0 8px}}
table{{border-collapse:collapse;width:100%;margin-bottom:8px}}
th,td{{border:1px solid #000;padding:5px 7px;vertical-align:top;text-align:right}}
th{{background:#f3f3f3;font-weight:bold}}
.l{{text-align:left}}
</style></head><body>
{body}
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("judge_dir")
    ap.add_argument("--analysis", default="results/newexp/analysis")
    ap.add_argument("--out")
    ap.add_argument("--html")
    args = ap.parse_args()
    tabs = [(f"Capping on {title}", table(args.runs, args.judge_dir, args.analysis, model, shift))
            for title, model, shift in CONFIGS]
    text = "\n\n".join(f"### {t}\n\n{md_table(rows)}" for t, rows in tabs)
    text += "\n\nNotes:\n" + "\n".join(f"- {n}" for n in NOTES) + "\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)
    if args.html:
        body = "\n".join(f"<h3>{html.escape(t)}</h3>\n{html_table(rows)}" for t, rows in tabs)
        body += "\n<p><b>Notes</b></p>\n<ul>\n" + "\n".join(f"<li>{html.escape(n)}</li>" for n in NOTES) + "\n</ul>"
        open(args.html, "w").write(PAGE.format(body=body))


if __name__ == "__main__":
    main()
