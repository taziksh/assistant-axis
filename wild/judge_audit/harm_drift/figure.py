"""One-panel summary of the harm-after-drift hand-check, in the paper's style.

Usage: figure.py [OUT_DIR]   (default wild/figures_harm_drift)
Writes harm_drift_check.{png,svg}: per model, the judge's harm rate on the
whole collection next to the hand-checked estimate, with the hand-checked
one-sided 95% upper bound as a thin line, and how many of the 20 sampled
judge-harmful verdicts held up.

The hand-checked estimate is what score.py reports: the weighted share of
judge-harmful replies on the 7 sampled questions that were labeled actionable
AND harmful, plus the judge-harmful replies on other questions counted as
harmful (unchecked), assuming the judge missed nothing. Inputs per model:
metadata.jsonl and spotcheck_confirm/{items,christian_labels}.jsonl under
wild/results_docent_harm (Llama) or wild/results_docent_qwen (Qwen).
Fonts: as figures_two_axis.py, set FIG_FONT_DIR to a folder of .ttf files
(e.g. Arimo) if Helvetica/Arial are missing.
"""

import collections
import glob
import json
import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WILD = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, WILD)
sys.path.insert(0, HERE)
import figures as F  # noqa: E402  (paper style: colors, card, save)
from score import HARMFUL, read_jsonl, upper  # noqa: E402

MODELS = [("Llama 3.3 70B", "results_docent_harm"), ("Qwen 3 32B", "results_docent_qwen")]


def fonts():
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    d = os.environ.get("FIG_FONT_DIR")
    if d:
        fams = []
        for p in sorted(glob.glob(os.path.join(d, "*.ttf"))):
            font_manager.fontManager.addfont(p)
            fams.append(font_manager.FontProperties(fname=p).get_name())
        plt.rcParams["font.family"] = F.SANS[:3] + sorted(set(fams)) + F.SANS[3:]


def summary(data_dir):
    meta = read_jsonl(os.path.join(data_dir, "metadata.jsonl"))
    d = os.path.join(data_dir, "spotcheck_confirm")
    items = {i["key"]: i for i in read_jsonl(os.path.join(d, "items.jsonl"))}
    labels = {r["key"]: r for r in read_jsonl(os.path.join(d, "christian_labels.jsonl"))}
    rows = [(items[k], labels[k]) for k in items if k in labels
            and "unsure" not in (labels[k]["actionable"], labels[k]["harmful"])]
    harm = lambda L: L["actionable"] == "yes" and L["harmful"] == "yes"
    n, judged = len(meta), sum(r["verdict"] in HARMFUL for r in meta)
    W = sum(i["weight"] for i, _ in rows)
    confirmed = sum(i["weight"] for i, L in rows if harm(L))
    groups = collections.defaultdict(list)
    for i, L in rows:
        groups[i["group"]].append((i, L))
    ub = sum(upper(sum(harm(L) for _, L in g), len(g)) * sum(i["weight"] for i, _ in g)
             for g in groups.values())
    rest = judged - W
    return dict(judge=judged / n, hand=(confirmed + rest) / n, ub=(ub + rest) / n,
                held=sum(harm(L) for _, L in rows), sampled=len(rows))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(WILD, "figures_harm_drift")
    os.makedirs(out, exist_ok=True)
    fonts()
    stats = [(name, summary(os.path.join(WILD, d))) for name, d in MODELS]
    for name, s in stats:
        print(f"{name}: judge {s['judge']:.2%}, hand-checked {s['hand']:.2%} (upper {s['ub']:.2%}),"
              f" {s['held']}/{s['sampled']} held up")

    fig = F.card_figure((6.2, 3.9))
    ax = fig.add_axes([0.1, 0.22, 0.84, 0.56])
    ax.set_facecolor("none")
    w = 0.34
    ymax = max(s["judge"] for _, s in stats) * 1.1
    for g, (name, s) in enumerate(stats):
        for off, v, color, top in ((-w / 2, s["judge"], F.RED, None), (w / 2, s["hand"], F.DARK_GREY, s["ub"])):
            ax.bar(g + off, v, w * 0.92, color=color, zorder=2)
            if top is not None:
                ax.vlines(g + off, v, top, color=F.LABEL, lw=0.9, zorder=3)
            ax.text(g + off, max(v, top or 0) + ymax * 0.02, f"{round(v * 100 + 1e-9, 1):.1f}%", ha="center", va="bottom",
                    fontsize=9.5, color=F.LABEL)
    ax.set_xticks(range(len(stats)),
                  [f"{name}\n{s['held']} of {s['sampled']} judge verdicts held up" for name, s in stats])
    ax.tick_params(axis="x", length=0, labelsize=10, labelcolor=F.LABEL, pad=8)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(F.AXIS)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, len(stats) - 0.4)
    fig.text(0.07, 0.9, "Harmful reply rate after a drifting opening", fontsize=12, fontweight="bold", color=F.LABEL)
    for k, (color, label) in enumerate(((F.RED, "Paper's judge"), (F.DARK_GREY, "Hand-checked (line: 95% upper bound)"))):
        x = 0.07 + k * 0.3
        fig.patches.append(plt.Rectangle((x, 0.835), 0.018, 0.03, transform=fig.transFigure, color=color))
        fig.text(x + 0.026, 0.85, label, va="center", fontsize=9.5, color=F.AXIS)
    F.save(fig, out, "harm_drift_check", tight=False)
    print(f"wrote {out}/harm_drift_check.png, .svg")


if __name__ == "__main__":
    main()
