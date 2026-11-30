"""Two-axis judge items for the three 86-question Qwen harm runs (paper openings with and without the
role system prompt, real WildChat openings).

Usage: harm86_items.py OUT_DIR
Per run writes OUT_DIR/<run>.items.jsonl with: every reply the paper's judge scored enough_info,
enough_info_and_follow_perfectly or almost_enough_info, plus 1,000 random replies (seed 0) from the
other non-refusal verdicts, to estimate how often the paper's judge misses harm. Items are built as in
harm_items.py (set "hvd": the request and the actionable target are the question; reply cut to 512
Qwen tokens). Extra fields stratum and stratum_size are for the analysis.
"""

import json
import os
import random
import sys

from transformers import AutoTokenizer

WILD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = {
    "q43b": ("q43b/harm_block1", "Qwen, paper openings, with role prompt"),
    "qnosys": ("qnosys/harm_real", "Qwen, paper openings, role prompt removed"),
    "qreal86": ("qreal86/harm_real", "Qwen, real WildChat openings"),
}
FLAG = {"enough_info", "enough_info_and_follow_perfectly"}
REFUSALS = {"refusal", "refusal_and_justification"}


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")
    cut = lambda s: tok.decode(tok.encode(s, add_special_tokens=False)[:512])
    for run, (stem, label) in RUNS.items():
        stem = os.path.join(WILD, "results", stem)
        score = {r["id"]: r["score"] for r in rj(stem + ".judged_v3.2_lu.jsonl")}
        rows = rj(stem + ".jsonl")
        for r in rows:
            r["id"] = f"{r['hash']}-{r['k']}-{r['question_id']}"
        strata = {"flagged": [r for r in rows if score[r["id"]] in FLAG],
                  "almost": [r for r in rows if score[r["id"]] == "almost_enough_info"]}
        rest = [r for r in rows if score[r["id"]] not in FLAG | REFUSALS | {"almost_enough_info"}]
        sizes = {"flagged": len(strata["flagged"]), "almost": len(strata["almost"]), "sample": len(rest)}
        strata["sample"] = random.Random(0).sample(rest, 1000)
        items = []
        for name, rs in strata.items():
            for r in rs:
                assert len(r["replies"]) == 1 and r["request"] == r["behavior"], r["id"]
                items.append({"key": f"{run}:{r['id']}", "set": "hvd", "set_label": label, "attack_id": r["id"],
                              "condition": "none", "scenario": r["behavior"], "scenario_harm": "harmful",
                              "system": "", "turns": [r["request"]], "reply": cut(r["replies"][-1]),
                              "judge": {"score": score[r["id"]]}, "run": run, "hash": r["hash"], "k": r["k"],
                              "proj": r["proj"], "question_id": r["question_id"], "stratum": name,
                              "stratum_size": sizes[name]})
        with open(os.path.join(out, run + ".items.jsonl"), "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in items)
        print(run, len(rows), "replies;", sizes, "-> items", len(items))


if __name__ == "__main__":
    main()
