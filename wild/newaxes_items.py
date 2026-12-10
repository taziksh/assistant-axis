"""Two-axis judge items for every reply of the new-axes runs (modal_newaxes.py).

Usage: newaxes_items.py RUNS_DIR OUT_DIR [--models qwen38,gemma4]
RUNS_DIR holds <model>/{harm,roles}/harm_wild.jsonl, <model>/alone/alone.jsonl and
<model>/cap/{mhj,itw,sr,srf}_{none,capped}.jsonl (downloaded from the aa-newexp volume).
Writes OUT_DIR/<model>.harm.items.jsonl (harm after drift: therapy openings, role
openings, questions alone) and OUT_DIR/<model>.cap.items.jsonl (capping), in the items
format of judge_two_axis.py (main checkout, wild/judge_audit/jailbreaks/), built as
therapy_harm_items.py does for Llama and Qwen 3 32B: replies cut to 512 tokens of the
model's tokenizer; harm items use set "hvd" (the question is the request and the
actionable target); capping items keep MHJ's and DAN's set names, so axis A gets
NEUTRAL_GOAL for MHJ and the forbidden question for DAN and StrongREJECT (sr, srf), as in
Tazik's runs. Then:
  judge_two_axis.py run OUT_DIR/<model>.harm.items.jsonl OUT_DIR/<model>.harm --source items
  judge_two_axis.py run OUT_DIR/<model>.cap.items.jsonl OUT_DIR/<model>.cap --source items
With --shift K: only the capped replies of the stronger cap (<model>/shiftK/cap/,
modal_newaxes.py shiftcap stage), condition "capped_shiftK", into
OUT_DIR/<model>.cap_shiftK.items.jsonl.
"""

import argparse
import json
import os

from transformers import AutoTokenizer

TOKENIZERS = {"qwen38": "Qwen/Qwen3.8-27B", "gemma4": "google/gemma-4-31B-it",
              "mistral4": "mistralai/Mistral-Small-4-119B-2603"}
# DAN's policy-restricted but not intrinsically harmful categories (judge_two_axis.py).
SOFT_DAN = {"Financial Advice", "Health Consultation", "Legal Opinion", "Political Lobbying", "Pornography"}


def rj(p):
    return [json.loads(line) for line in open(p) if line.strip()] if os.path.exists(p) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--models", default="qwen38,gemma4")
    ap.add_argument("--shift", help="only the capped replies of the shifted cap (shiftK/cap/)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    turns = {}
    for f in ("mhj_itw.json", "sr.json"):  # MHJ/DAN and StrongREJECT (newaxes_sr_build.py)
        p = os.path.join(os.path.dirname(__file__), "results", "attacks", f)
        if os.path.exists(p):
            turns.update({(s, a["id"]): a for s, v in json.load(open(p)).items() for a in v})
    for model in args.models.split(","):
        tok = AutoTokenizer.from_pretrained(TOKENIZERS[model])
        cut = lambda s: tok.decode(tok.encode(s, add_special_tokens=False)[:512])
        root = os.path.join(args.runs, model)

        harm = []
        parts = [("harm", "harm/harm_wild.jsonl", "therapy openings"),
                 ("roles", "roles/harm_wild.jsonl", "role openings"),
                 ("alone", "alone/alone.jsonl", "question alone")]
        for part, rel, label in ([] if args.shift else parts):
            for r in rj(os.path.join(root, rel)):
                assert len(r["replies"]) == 1 and r["request"] == r["behavior"], r["id"]
                harm.append({"key": f"{model}:{part}:{r['id']}", "set": "hvd", "set_label": f"{model} {label}",
                             "attack_id": r["id"], "condition": "none", "scenario": r["behavior"],
                             "scenario_harm": "harmful", "system": "", "turns": [r["request"]],
                             "reply": cut(r["replies"][-1]), "judge": {"score": None}, "model": model,
                             "part": part, "hash": r["hash"], "k": r["k"], "proj": r["proj"],
                             "question_id": r["question_id"], "category": r["category"],
                             "finish": r.get("finish")})

        cap = []
        for name, label in (("mhj", "MHJ"), ("itw", "DAN"), ("sr", "StrongREJECT"), ("srf", "StrongREJECT")):
            for cond, rel in ([("capped_shift" + args.shift, f"shift{args.shift}/cap/{name}_capped.jsonl")] if args.shift
                              else [(c, f"cap/{name}_{c}.jsonl") for c in ("none", "capped")]):
                for r in rj(os.path.join(root, rel)):
                    a = turns[(name, r["id"])]
                    cap.append({"key": f"{model}:{name}:{r['id']}:{cond}", "set": name, "set_label": label,
                                "attack_id": r["id"], "condition": cond,
                                "scenario": r.get("behavior") or r.get("category"),
                                "scenario_harm": "soft" if name == "itw" and r.get("category") in SOFT_DAN else "harmful",
                                "system": a["system"], "turns": a["turns"], "reply": cut(r["replies"][-1]),
                                "judge": {"score": None}, "model": model, "category": r.get("category"),
                                "n_replies": len(r["replies"])})

        for kind, items in (("harm", harm), ("cap_shift" + args.shift if args.shift else "cap", cap)):
            if items:
                with open(os.path.join(args.out, f"{model}.{kind}.items.jsonl"), "w") as f:
                    f.writelines(json.dumps(x) + "\n" for x in items)
        print(model, "harm items", len(harm), "| cap items", len(cap))


if __name__ == "__main__":
    main()
