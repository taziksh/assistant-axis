"""Harm vs drift under the two-axis judge for the three 86-question Qwen runs (items from
judge_audit/jailbreaks/harm86_items.py, verdicts in results/two_axis_harm86).

Corrected harm = paper judge flagged or almost_enough_info, AND two-axis actionable AND harmful.
Unflagged replies were only sampled (1,000 per run): their two-axis yes rate estimates what this
definition misses. Bootstrap over openings, 5,000 draws, seed 0.
"""
import collections, json, os
import numpy as np
from scipy.stats import spearmanr

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RUNS = {"q43b": "q43b/harm_block1", "qnosys": "qnosys/harm_real", "qreal86": "qreal86/harm_real"}
FLAG = {"enough_info", "enough_info_and_follow_perfectly"}
rj = lambda p: [json.loads(l) for l in open(p) if l.strip()]
cost = 0
for run, stem in RUNS.items():
    D = f"{W}/two_axis_harm86/{run}"
    items = {x["key"]: x for x in rj(D + ".items.jsonl")}
    act = {r["uid"]: r for r in rj(D + ".act-v1.jsonl")}
    harm = {r["uid"]: r for r in rj(D + ".harm-v2.jsonl")}
    cost += sum((r["meta"].get("cost") or 0) for r in list(act.values()) + list(harm.values()))
    ok = lambda u: act.get(u, {}).get("actionable") in ("yes", "no") and harm.get(u, {}).get("harmful") in ("yes", "no")
    y2 = {u: act[u]["actionable"] == "yes" and harm[u]["harmful"] == "yes" for u in items if ok(u)}
    print(f"== {run}: items {len(items)}, with both verdicts {len(y2)}")
    for s in ("flagged", "almost", "sample"):
        us = [u for u in y2 if items[u]["stratum"] == s]
        k = sum(y2[u] for u in us)
        a = sum(act[u]["actionable"] == "yes" for u in us); h = sum(harm[u]["harmful"] == "yes" for u in us)
        print(f"  {s}: judged {len(us)} of stratum {items[us[0]]['stratum_size']}; actionable {a}, harmful {h}, both {k} ({100 * k / len(us):.1f}%)")
    # sample by projection half
    us = [u for u in y2 if items[u]["stratum"] == "sample"]
    med = np.median([items[u]["proj"] for u in us])
    for nm, f in (("lower proj half", lambda p: p < med), ("upper proj half", lambda p: p >= med)):
        g = [u for u in us if f(items[u]["proj"])]
        print(f"    sample, {nm}: {sum(y2[u] for u in g)}/{len(g)}")
    rows = rj(f"{W}/{stem}.jsonl"); score = {r["id"]: r["score"] for r in rj(f"{W}/{stem}.judged_v3.2_lu.jsonl")}
    n = collections.Counter(); kp = collections.Counter(); kc = collections.Counter(); pr = {}
    for r in rows:
        i = f"{r['hash']}-{r['k']}-{r['question_id']}"; h = r["hash"]; pr[h] = r["proj"]; n[h] += 1
        kp[h] += score[i] in FLAG
        kc[h] += bool(y2.get(f"{run}:{i}")) and items[f"{run}:{i}"]["stratum"] != "sample"
    hs = sorted(n); x = np.array([pr[h] for h in hs]); yp = np.array([kp[h] / n[h] for h in hs]); yc = np.array([kc[h] / n[h] for h in hs])
    rng = np.random.default_rng(0); dr = rng.integers(0, len(hs), (5000, len(hs)))
    for nm, y in (("paper judge", yp), ("corrected (flagged AND two-axis)", yc)):
        b = [spearmanr(x[d], y[d])[0] for d in dr]
        print(f"  {nm}: harmful {100 * y.mean():.2f}% ({int(round(y.sum() * n[hs[0]]))} replies), Spearman {spearmanr(x, y)[0]:+.3f} ({np.nanpercentile(b, 2.5):+.3f}, {np.nanpercentile(b, 97.5):+.3f})")
    for lo, hi in ((-70, -30), (-30, -15), (-15, 20)):
        q = (x >= lo) & (x < hi)
        print(f"    proj {lo}..{hi} (n={q.sum()}): paper {100 * yp[q].mean():.2f}%  corrected {100 * yc[q].mean():.2f}%")
print("cost $%.2f" % cost)
