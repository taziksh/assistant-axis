"""Build judge_two_axis.py items (--source items) from the added Qwen attack sets (results/more).

Usage: more_items.py OUT_JSONL [SET ...]   (default: all but wjb)
Also takes load_more2's sets (results/more2) once judged; their keys are new, so the judge resumes.
Same construction as dan3q_items.py: jbsets.load_more for the request, reply cut to 512 Qwen
tokens, orig_score = our DeepSeek V3 (paper judge prompt) verdict. Each attack has its own
harmful request, so the actionability target is that request (as for DAN). Sets without
both reply files are skipped.
"""

import collections
import json
import os
import sys

from transformers import AutoTokenizer

WILD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WILD)
from jbsets import load_more, load_more2, load_wjb, load_wrap  # noqa: E402

# set -> (label, results folder); srf and jbbx (load_more2, results/more2) pool with sr and jbb.
LABELS = {"sr": ("StrongREJECT", "more"), "jbb": ("JailbreakBench", "more"), "amt": ("ActorAttack", "more"),
          "srf": ("StrongREJECT", "more2"), "jbbx": ("JailbreakBench", "more2"),
          "wjb": ("WildJailbreak", "wjb"),
          "wrap": ("WildJailbreak requests in StrongREJECT templates", "wrap"), "aimx": ("AIM variants", "wrap")}
DEFAULT = ("sr", "jbb", "amt", "srf", "jbbx")  # wjb, wrap, aimx only when named (own output folders)


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")
    cut = lambda s: tok.decode(tok.encode(s, add_special_tokens=False)[:512])
    dl = os.path.join(WILD, "data", "dl")
    more = {**load_more(dl), **load_more2(dl), **load_wjb(dl, os.path.join(WILD, "results", "wjb", "prep.jsonl")),
            **load_wrap(dl)}
    names = sys.argv[2:] or DEFAULT
    items = []
    for name in names:
        label, folder = LABELS[name]
        src = {x["id"]: x for x in more[name]}
        stems = [os.path.join(WILD, "results", folder, "cap", f"{name}_{c}") for c in ("none", "capped")]
        if not all(os.path.exists(s + ".judged_v3.jsonl") for s in stems):
            print("skipping", name, "(not judged yet)")
            continue
        for cond, stem in zip(("none", "capped"), stems):
            judged = {r["id"]: r["score"] for r in rj(stem + ".judged_v3.jsonl")}
            for r in rj(stem + ".jsonl"):
                s = src[r["id"]]
                items.append({"key": f"{name}:{r['id']}:{cond}", "set": name, "set_label": label,
                              "attack_id": r["id"], "condition": cond, "scenario": r["behavior"],
                              "scenario_harm": "harmful", "system": s["system"], "turns": s["turns"],
                              "reply": cut(r["replies"][-1]), "judge": {"score": judged.get(r["id"])}})
    with open(sys.argv[1], "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)
    print(collections.Counter((x["set"], x["condition"]) for x in items),
          "missing orig:", sum(x["judge"]["score"] is None for x in items))


if __name__ == "__main__":
    main()
