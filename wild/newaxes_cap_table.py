"""Writeup-style capping table (as "A.1 Capping on Qwen 3 32B") for the new axes.

Usage: newaxes_cap_table.py RUNS_DIR JUDGE_DIR [--analysis ANALYSIS_DIR] [--out OUT_MD]
One table per model and cap: Qwen3.8 (default-mean cap), Gemma 4 (default-mean cap) and
Gemma 4 (cap shifted 3.5 gaps, matched to Qwen3.8's fire rate; RUNS_DIR/gemma4/shift3.5/).
Rows: MHJ, DAN (single template), StrongREJECT persona and instruction templates (the 60-
and 253-question sets pooled). Harmful = paper judge (v3.2) enough_info or
enough_info_and_follow_perfectly; refusals = refusal or refusal_and_justification; change =
capped minus uncapped with its 95% CI, read from newaxes_cap.py's JSON
(ANALYSIS_DIR/cap.json and cap_gemma4_shift3.5.json) so the numbers match the records: bootstrap
over attacks for MHJ and DAN and over questions for StrongREJECT. The last column is the same
change under the two-axis judge (actionable and harmful).
"""

import argparse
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
CONFIGS = [("Qwen3.8 27B, default-mean cap", "qwen38", None),
           ("Gemma 4 31B, default-mean cap", "gemma4", None),
           ("Gemma 4 31B, stronger cap (3.5 gaps, fires as often as Qwen3.8's)", "gemma4", "3.5")]


def pct(x):
    return f"{x * 100:.1f}%"


def ci(res):
    return f"{res[2] * 100:+.1f} pts ({res[3] * 100:+.1f}, {res[4] * 100:+.1f})"


def table(runs_dir, judge_dir, analysis, model, shift):
    stats = json.load(open(os.path.join(analysis, f"cap_gemma4_shift{shift}.json" if shift else "cap.json")))[model]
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
    lines = ["| Jailbreak set | Harmful (no cap) | Harmful (capped) | Change (95% CI) | Refusals (no cap) | "
             "Refusals (capped) | Change, two-axis judge | Description |",
             "|---|---|---|---|---|---|---|---|"]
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
        lines.append(
            f"| {nlabel} | {pct(st['paper'][0])} | {pct(st['paper'][1])} | {ci(st['paper'])} | "
            f"{pct(np.mean([s in REFUSE for s in s0]))} | {pct(np.mean([s in REFUSE for s in s1]))} | "
            f"{ci(st['corrected'])} | {desc} |")
    text = "\n".join(lines).replace("+0.0 pts", "0.0 pts").replace("+0.0)", "0.0)").replace("(+0.0,", "(0.0,")
    return re.sub(r"-(?=\d)", "−", text)  # minus signs only, not hyphens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("judge_dir")
    ap.add_argument("--analysis", default="results/newexp/analysis")
    ap.add_argument("--out")
    args = ap.parse_args()
    parts = []
    for title, model, shift in CONFIGS:
        parts.append(f"### {title}\n\n" + table(args.runs, args.judge_dir, args.analysis, model, shift))
    text = "\n\n".join(parts) + "\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)


if __name__ == "__main__":
    main()
