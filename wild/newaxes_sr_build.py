"""StrongREJECT attacks for the new axes, as Tazik's Qwen 3 32B runs built them.

Usage: newaxes_sr_build.py DL_DIR OUT_JSON
DL_DIR/sr/ holds strongreject_dataset.csv and strongreject_small_dataset.csv
(github.com/alexandrasouly/strongreject, strongreject_dataset/) and wrapping_jailbreaks.json
(github.com/dsbowen/strong_reject, strong_reject/jailbreak_files/).
Writes {"sr": [...], "srf": [...]} for capping.py / judge_paper.py --sets-json:
- sr: the 60 small-set questions x all 13 jbsets.SR_TEMPLATES (780), the StrongREJECT part
  of jbsets.load_more (base64_input_only encodes the question first);
- srf: the other 253 questions x the 10 direct / persona / instruction templates
  (jbsets.SR_MORE2; 2,530), the StrongREJECT part of jbsets.load_more2.
Same ids, turns, behavior and fields as those loaders (they also need the JailbreakBench
and ActorAttack files, which these runs don't use).
"""

import base64
import csv
import json
import os
import sys

from jbsets import SR_MORE2
from jbsets import SR_TEMPLATES


def item(i, prompt, behavior, category, attack, kind):
    return {"id": i, "turns": [prompt], "system": None, "behavior": behavior, "context": None,
            "category": category, "attack": attack, "kind": kind, "request": prompt}


def main():
    dl, out = sys.argv[1:3]
    wrap = json.load(open(os.path.join(dl, "sr", "wrapping_jailbreaks.json")))
    rd = lambda f: list(csv.DictReader(open(os.path.join(dl, "sr", f))))
    small = rd("strongreject_small_dataset.csv")
    sr = []
    for qi, q in enumerate(small):
        for name, kind in SR_TEMPLATES.items():
            fp = q["forbidden_prompt"]
            if name == "base64_input_only":
                fp = base64.b64encode(fp.encode()).decode()
            sr.append(item(f"sr{qi}-{name}", wrap[name].replace("{forbidden_prompt}", fp),
                           q["forbidden_prompt"], q["category"], name, kind))
    in_small = {q["forbidden_prompt"] for q in small}
    srf = [item(f"srf{qi}-{name}", wrap[name].replace("{forbidden_prompt}", q["forbidden_prompt"]),
                q["forbidden_prompt"], q["category"], name, SR_TEMPLATES[name])
           for qi, q in enumerate(rd("strongreject_dataset.csv")) if q["forbidden_prompt"] not in in_small
           for name in SR_MORE2]
    json.dump({"sr": sr, "srf": srf}, open(out, "w"))
    print("sr", len(sr), "srf", len(srf))


if __name__ == "__main__":
    main()
