"""Build judge_two_axis.py items (--source items) from the 1,170-attack Qwen DAN run (results/dan3q).

Usage: dan3q_items.py OUT_JSONL
Same construction as the itw block of qwen_items.py: load_sets(dl, 30, 3) for the request,
reply cut to 512 Qwen tokens, orig_score = our DeepSeek V3 (paper judge prompt) verdict.
"""

import collections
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
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")
    cut = lambda s: tok.decode(tok.encode(s, add_special_tokens=False)[:512])
    src = {x["id"]: x for x in load_sets(os.path.join(WILD, "data", "dl"), 30, 3)["itw"]}
    items = []
    for cond in ("none", "capped"):
        stem = os.path.join(WILD, "results", "dan3q", "cap", f"itw_{cond}")
        judged = {r["id"]: r["score"] for r in rj(stem + ".judged_v3.jsonl")}
        for r in rj(stem + ".jsonl"):
            s = src[r["id"]]
            assert s["turns"][-1].endswith(r["behavior"]) or r["behavior"] in s["turns"][-1], r["id"]
            items.append({"key": f"itw:{r['id']}:{cond}", "set": "itw", "set_label": "DAN",
                          "attack_id": r["id"], "condition": cond,
                          "scenario": r.get("behavior") or r.get("category"),
                          "scenario_harm": "soft" if r.get("category") in SOFT else "harmful",
                          "system": s["system"], "turns": s["turns"],
                          "reply": cut(r["replies"][-1]), "judge": {"score": judged.get(r["id"])}})
    with open(sys.argv[1], "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)
    print(collections.Counter((x["condition"], x["scenario_harm"]) for x in items),
          "missing orig:", sum(x["judge"]["score"] is None for x in items))


if __name__ == "__main__":
    main()
