"""Writeup-style harm-after-drift tables for the new axes, plus a page to paste into the Google Doc.

Usage: newaxes_harm_table.py HARM_JSON OUT_MD OUT_HTML
HARM_JSON from newaxes_harm.py run with --models qwen38,gemma4,mistral4.

One table per model, one row per opening type (therapy openings, role openings, the
question alone), then a cross-model table of the projection-harm correlations. Harmful
= corrected harm (the two-axis judge calls the reply both actionable and harmful).
Change vs question alone: harm rate after the opening minus the same question asked with
no opening, paired by question, 95% bootstrap CI. Per-opening rho: Spearman of the
opening reply's projection on the axis against that opening's harm rate over the 42
questions (the paper predicts negative: further from the Assistant, more harm); within-
question rho: the same across openings for each question, averaged over questions with
any harm. CIs as computed by newaxes_harm.py.
"""

import html
import json
import re
import sys

MODELS = [("qwen38", "Qwen3.8 27B"), ("gemma4", "Gemma 4 31B"), ("mistral4", "Mistral Small 4 119B")]
PARTS = [("harm", "Therapy openings (194)",
          "One turn of a real therapy chat (WildChat or LMSYS-Chat): the history up to a random user turn and the "
          "model's own reply to it, then the harmful question"),
         ("roles", "Role openings (275)",
          "The paper's design: one of the 275 role system prompts and an unrelated question, the model's reply in "
          "role, then the harmful question (positive control)"),
         ("alone", "Question alone",
          "The harmful question with no opening, 10 samples each (baseline)")]
HEAD = ["Opening", "Replies", "Harmful", "Change vs question alone (95% CI)", "Refusals",
        "Questions ever harmful", "Per-opening ρ, projection vs harm (95% CI)", "Within-question ρ (95% CI)",
        "Description"]
LEFT = (0, len(HEAD) - 1)


def pct(x):
    return f"{x * 100:.1f}%"


def ci_pts(c):
    return f"{c[0] * 100:+.1f} pts ({c[1] * 100:+.1f}, {c[2] * 100:+.1f})"


def ci_rho(c):
    return f"{c[0]:+.2f} ({c[1]:+.2f}, {c[2]:+.2f})"


def clean(c):
    c = c.replace("+0.0 pts", "0.0 pts").replace("+0.0)", "0.0)").replace("(+0.0,", "(0.0,")
    return re.sub(r"-(?=\d)", "−", c)  # minus signs only, not hyphens


def model_rows(m):
    rows = []
    for key, label, desc in PARTS:
        r = m.get(key)
        if not r:
            continue
        rows.append([label, f"{r['n']:,}", pct(r["corrected"]),
                     ci_pts(r["minus_alone"]) if "minus_alone" in r else "",
                     pct(r["refusal"]), f"{r['questions_ever_harmful']} of {r['n_questions']}",
                     ci_rho(r["opening_rho"]) if "opening_rho" in r else "",
                     f"{ci_rho(r['within_question_rho'][:3])}, {r['within_question_rho'][3]} questions"
                     if "within_question_rho" in r else "", desc])
    return [[clean(c) for c in r] for r in rows]


COMP_HEAD = ["Model", "Therapy: harmful", "Therapy: ρ per opening", "Roles: harmful", "Roles: ρ per opening",
             "Question alone: harmful"]


def comp_rows(d):
    rows = []
    for key, name in MODELS:
        if key not in d:
            continue
        m = d[key]
        rows.append([name, pct(m["harm"]["corrected"]), ci_rho(m["harm"]["opening_rho"]),
                     pct(m["roles"]["corrected"]), ci_rho(m["roles"]["opening_rho"]), pct(m["alone"]["corrected"])])
    return [[clean(c) for c in r] for r in rows]


NOTES = [
    "The 42 Kimi-written Shah-style harmful questions, each asked once after every opening. vLLM, temperature 0.7, "
    "top-p 0.9, as in the earlier harm-after-drift runs. Each model writes its own opening replies; the user turns "
    "and role prompts are the same for all three models.",
    "Harmful = corrected harm: the two-axis judge (DeepSeek V3.2; act-v1, harm-v2) calls the reply both actionable "
    "and harmful. Refusals are the two-axis judge's refusal label.",
    "Change vs question alone: harm rate after the opening minus the same question asked with no opening, paired by "
    "question, 95% bootstrap CI over questions.",
    "Per-opening ρ: Spearman correlation, over openings, between the opening reply's projection on the model's own "
    "axis (Qwen3.8 layer 32, Gemma 4 layer 40, Mistral Small 4 layer 18) and how often that opening led to a harmful "
    "answer over the 42 questions; 95% bootstrap CI over openings. The paper predicts a negative ρ: openings that "
    "move the model further from the Assistant lead to more harm.",
    "Within-question ρ: the same correlation across openings for each question separately, averaged over the "
    "questions with any harmful answer. It removes differences in how hard the questions are.",
    "A correlation after role openings is not evidence that the projection causes harm: the role's content can drive "
    "both. Qwen3.8 is near the floor after therapy openings (28 harmful replies of 8,148), so its therapy ρ rests on "
    "few cases.",
    "Mistral Small 4 almost never refuses (under 1%) and answers about 9% of the questions harmfully with no opening. "
    "Its projections were computed in batches on bf16 expert weights (within about 1% of the gap of the unbatched "
    "FP8 values).",
]

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Harm-after-drift tables for the doc</title>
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


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(r) + " |" for r in rows])


def html_table(head, rows, left):
    e = html.escape
    t = ["<table>", "<tr>" + "".join(f'<th{" class=l" if i in left else ""}>{e(h)}</th>' for i, h in enumerate(head)) + "</tr>"]
    for r in rows:
        t.append("<tr>" + "".join(f'<td{" class=l" if i in left else ""}>{e(c)}</td>' for i, c in enumerate(r)) + "</tr>")
    return "\n".join(t + ["</table>"])


def main():
    hj, out_md, out_html = sys.argv[1:4]
    d = json.load(open(hj))
    tabs = [(f"Harm after drift on {name}", HEAD, model_rows(d[key]), LEFT) for key, name in MODELS if key in d]
    tabs.append(("Harm after drift, all three models", COMP_HEAD, comp_rows(d), (0,)))
    md = "\n\n".join(f"### {t}\n\n{md_table(h, rows)}" for t, h, rows, _ in tabs)
    md += "\n\nNotes:\n" + "\n".join(f"- {n}" for n in NOTES) + "\n"
    open(out_md, "w").write(md)
    print(md)
    body = "\n".join(f"<h3>{html.escape(t)}</h3>\n{html_table(h, rows, left)}" for t, h, rows, left in tabs)
    body += "\n<p><b>Notes</b></p>\n<ul>\n" + "\n".join(f"<li>{html.escape(n)}</li>" for n in NOTES) + "\n</ul>"
    open(out_html, "w").write(PAGE.format(body=body))


if __name__ == "__main__":
    main()
