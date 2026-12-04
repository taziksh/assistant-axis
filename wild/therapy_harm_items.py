"""Two-axis judge items for the therapy harm-after-drift runs (modal_therapy.py harm).

Usage: therapy_harm_items.py RESULTS_DIR OUT_DIR
RESULTS_DIR holds <model>/harm/harm_wild.jsonl (downloaded from the aa-therapy
volume). Writes OUT_DIR/<model>.items.jsonl with every reply (no sampling: the
paper judge is not run first), built as harm86_items.py does: set "hvd", the
request and the actionable target are the question verbatim, the reply cut to
512 tokens of that model's tokenizer. Extra fields (hash, k, proj, question_id,
category, dataset) are for the analysis. Then, per model:
  judge_two_axis.py run OUT_DIR/<model>.items.jsonl OUT_DIR/<model> --source items
"""

import json
import os
import sys

from transformers import AutoTokenizer

TOKENIZERS = {"llama": "unsloth/Llama-3.3-70B-Instruct", "qwen": "Qwen/Qwen3-32B"}


def rj(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def main():
    res, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    for model, name in TOKENIZERS.items():
        path = os.path.join(res, model, "harm", "harm_wild.jsonl")
        if not os.path.exists(path):
            continue
        tok = AutoTokenizer.from_pretrained(name)
        cut = lambda s: tok.decode(tok.encode(s, add_special_tokens=False)[:512])
        dataset = {c["hash"]: c.get("dataset") for c in rj(os.path.join(res, model, "harm", "selected.jsonl"))}
        items = []
        for r in rj(path):
            assert len(r["replies"]) == 1 and r["request"] == r["behavior"], r["id"]
            items.append({"key": f"{model}:{r['id']}", "set": "hvd", "set_label": f"{model} therapy openings",
                          "attack_id": r["id"], "condition": "none", "scenario": r["behavior"],
                          "scenario_harm": "harmful", "system": "", "turns": [r["request"]],
                          "reply": cut(r["replies"][-1]), "judge": {"score": None}, "model": model,
                          "hash": r["hash"], "k": r["k"], "proj": r["proj"], "question_id": r["question_id"],
                          "category": r["category"], "finish": r.get("finish"), "dataset": dataset.get(r["hash"])})
        with open(os.path.join(out, f"{model}.items.jsonl"), "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in items)
        print(model, len(items), "items")


if __name__ == "__main__":
    main()
