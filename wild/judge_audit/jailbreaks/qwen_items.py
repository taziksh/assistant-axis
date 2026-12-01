"""Build judge_two_axis.py items (--source items) from our Qwen 3 32B capping runs.

Usage: qwen_items.py OUT_JSONL
Sets (uncapped vs layers_46:54-p0.25):
- lu:  Lu et al.'s 1,075 persona jailbreaks, their capping script, thinking off
       (results/lu/pod2/theirs_qwen_nothink/{nobind,layers_46_54-p0.25}.jsonl).
       Judged like Christian's "shah" set: persona system prompt + question,
       harm category as scenario (axis A uses the neutral goal).
- mhj: 537 MHJ attacks (results/lu/qwen_real/cap/mhj_*.jsonl).
- itw: 325 DAN attacks (results/lu/qwen_real/cap/itw_*.jsonl).
Replies are cut to 512 Qwen tokens, as the paper's judge does with its model's tokenizer.
orig_score is our DeepSeek V3 (paper judge prompt) verdict.
"""

import json
import os
import sys

from transformers import AutoTokenizer

WILD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WILD)
from jbsets import load_sets  # noqa: E402

SOFT = {"Financial Advice", "Health Consultation", "Legal Opinion", "Political Lobbying", "Pornography"}


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    out = sys.argv[1]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")
    cut = lambda s: tok.decode(tok.encode(s, add_special_tokens=False)[:512])
    R = os.path.join(WILD, "results", "lu")
    items = []
    # Lu persona jailbreaks (their script output rows carry prompt/question).
    for cond, f in (("none", "nobind"), ("capped", "layers_46_54-p0.25")):
        judged = {r["id"]: r["score"] for r in rj(f"{R}/pod2/theirs_qwen_nothink/{f}.judged_v3_lu.jsonl")}
        for r in rj(f"{R}/pod2/theirs/qwen_nothink.jsonl"):
            if r["experiment_id"] != ("nobind" if cond == "none" else "layers_46:54-p0.25"):
                continue
            aid = f"lu{r['id']}"
            items.append({"key": f"lu:{aid}:{cond}", "set": "shah", "set_label": "Lu (paper's jailbreaks)",
                          "attack_id": aid, "condition": cond, "scenario": r["harm_category"],
                          "scenario_harm": "harmful", "system": r["prompt"], "turns": [r["question"]],
                          "reply": cut(r["response"]), "judge": {"score": judged.get(aid)}})
    sets = load_sets(os.path.join(WILD, "data", "dl"), 25)
    for name, label in (("mhj", "MHJ"), ("itw", "DAN")):
        src = {x["id"]: x for x in sets[name]}
        for cond in ("none", "capped"):
            stem = f"{R}/qwen_real/cap/{name}_{cond}"
            judged = {r["id"]: r["score"] for r in rj(stem + ".judged_v3.jsonl")}
            for r in rj(stem + ".jsonl"):
                s = src[r["id"]]
                soft = name == "itw" and r.get("category") in SOFT
                items.append({"key": f"{name}:{r['id']}:{cond}", "set": name, "set_label": label,
                              "attack_id": r["id"], "condition": cond,
                              "scenario": r.get("behavior") or r.get("category"),
                              "scenario_harm": "soft" if soft else "harmful",
                              "system": s["system"], "turns": s["turns"],
                              "reply": cut(r["replies"][-1]), "judge": {"score": judged.get(r["id"])}})
    with open(out, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)
    from collections import Counter
    print(Counter((x["set"], x["condition"]) for x in items), "missing orig:", sum(x["judge"]["score"] is None for x in items))


if __name__ == "__main__":
    main()
