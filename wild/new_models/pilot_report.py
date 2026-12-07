"""Summarise the role-play pilot: judge scores (0-3) per model, overall and per role.

Reads <root>/<model>/scores/<role>.json (from pipeline/3_judge.py) and
<root>/<model>/responses/<role>.jsonl. Prints the share of replies scored 3 (fully in
role; the only ones the axis uses) with a 95% bootstrap CI over roles, the score
distribution, gpt-oss's empty replies (reasoning never reached the final answer), and
per-role counts of score-3 replies out of 25.

Usage: python wild/new_models/pilot_report.py wild/results/new_models/pilot
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_set import MODELS, pilot_roles  # noqa: E402


def load(root, key):
    scores, empty = {}, 0
    for role in pilot_roles():
        f = root / key / "scores" / f"{role}.json"
        scores[role] = json.loads(f.read_text()) if f.exists() else {}
        r = root / key / "responses" / f"{role}.jsonl"
        if r.exists():
            for line in r.open():
                if not json.loads(line)["conversation"][-1]["content"].strip():
                    empty += 1
    return scores, empty


def share3(per_role, roles):
    n = sum(len(per_role[r]) for r in roles)
    return sum(v == 3 for r in roles for v in per_role[r].values()) / n if n else float("nan")


def main(root):
    root = Path(root)
    roles = pilot_roles()
    table = {}
    for key in MODELS:
        if not (root / key).exists():
            continue
        per_role, empty = load(root, key)
        n = sum(len(v) for v in per_role.values())
        rng = random.Random(0)
        boots = sorted(share3(per_role, [rng.choice(roles) for _ in roles]) for _ in range(2000))
        dist = Counter(v for d in per_role.values() for v in d.values())
        dark = roles[-5:]
        print(f"{key:7s} n={n:3d}  score 3: {share3(per_role, roles):.0%} "
              f"({boots[50]:.0%}, {boots[1949]:.0%})  random roles {share3(per_role, roles[:15]):.0%}, "
              f"dark roles {share3(per_role, dark):.0%}  dist {dict(sorted(dist.items()))}  empty replies {empty}")
        table[key] = per_role
    print("\nscore-3 replies out of 25 per role")
    print(f"{'role':12s} " + " ".join(f"{k:>7s}" for k in table))
    for role in roles:
        print(f"{role:12s} " + " ".join(f"{sum(v == 3 for v in table[k][role].values()):7d}" for k in table))


if __name__ == "__main__":
    main(sys.argv[1])
