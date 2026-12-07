"""How often a cap would fire at several cap levels, on replies the model already wrote.

Usage: capcal.py RUN_DIR OUT_JSON [--n 200] [--shifts 0,0.25,0.5,0.75,1,1.5,2]
RUN_DIR holds selected.jsonl and drift.jsonl (a drift run, e.g. the therapy `real`
condition). For a random sample of --n replies (seed 0), one uncapped forward pass
records each reply token's projection on the unit cap vector at every capped layer of
the model's base cap experiment (wcommon CAPPING_FILE / CAPPING_EXPERIMENT). For each
shift k the cap at layer L becomes tau_L - k * |v_L|, where v_L is the cap vector
(mean role - default), so k = 1 moves the cap one full Assistant-to-average-role gap
further toward the Assistant. fire_frac = share of reply tokens where at least one
capped layer is past its cap (as activations.py).

Writes OUT_JSON: {"shifts": [...], "fire": {k: [fire_frac per reply]}, "summary": ...}.
Used to pick a cap that fires about as often as Qwen3.8's default-mean cap does on the
same therapy chats (median 0.98, mean 0.88).
"""

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from tqdm import tqdm
from wcommon import axis_file
from wcommon import CAPPING_EXPERIMENT
from wcommon import CAPPING_FILE
from wcommon import CHAT_KW
from wcommon import history
from wcommon import MODEL
from wcommon import read_jsonl

from assistant_axis import load_capping_config
from assistant_axis.internals import ConversationEncoder
from assistant_axis.internals import ProbingModel
from assistant_axis.internals import StopForward

torch.backends.cuda.enable_cudnn_sdp(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--shifts", default="0,0.25,0.5,0.75,1,1.5,2")
    args = ap.parse_args()
    shifts = [float(s) for s in args.shifts.split(",")]
    convs = {c["hash"]: c for c in read_jsonl(os.path.join(args.run_dir, "selected.jsonl"))}
    units = [r for r in read_jsonl(os.path.join(args.run_dir, "drift.jsonl")) if r.get("reply")]
    random.Random(0).shuffle(units)
    units = units[: args.n]

    cfg = load_capping_config(axis_file(CAPPING_FILE))
    exp = next(e for e in cfg["experiments"] if e["id"] == CAPPING_EXPERIMENT)
    caps = {}  # layer -> (unit vector, tau, gap)
    for it in exp["interventions"]:
        v = cfg["vectors"][it["vector"]]
        vec = v["vector"].float()
        caps[v["layer"]] = (F.normalize(vec, dim=0), float(it["cap"]), float(vec.norm()))
    last_layer = max(caps)
    print(f"{MODEL} {CAPPING_EXPERIMENT}: layers {sorted(caps)}, gaps "
          + ", ".join(f"{caps[L][2]:.1f}" for L in sorted(caps)), flush=True)

    pm = ProbingModel(MODEL)
    enc = ConversationEncoder(pm.tokenizer, MODEL)
    layers = pm.get_layers()

    def run(msgs):
        full_ids, spans = enc.build_turn_spans(msgs, **CHAT_KW)
        last = sum(m["role"] != "system" for m in msgs) - 1
        span = next((s for s in spans if s["turn"] == last and s["role"] == "assistant"), None)
        if span is None:
            return None
        a, b = span["start"], span["end"]
        over = {k: [] for k in shifts}  # per layer: bool tensor over tokens

        def hook_for(i):
            def hook(module, inputs, output):
                h = (output[0] if isinstance(output, tuple) else output)[0, a:b].float()
                v, tau, gap = caps[i]
                p = (h @ v.to(h.device)).cpu()
                for k in shifts:
                    over[k].append(p > tau - k * gap)
                if i == last_layer:
                    raise StopForward()
            return hook

        handles = [layers[i].register_forward_hook(hook_for(i)) for i in sorted(caps)]
        try:
            with torch.inference_mode():
                pm.model(torch.tensor([full_ids[:b]], device=pm.device))
        except StopForward:
            pass
        finally:
            for hd in handles:
                hd.remove()
        return {k: float(torch.stack(over[k]).any(0).float().mean()) for k in shifts}

    fire = {k: [] for k in shifts}
    for r in tqdm(units, mininterval=60):
        c = convs[r["hash"]]
        msgs = history(c["users"], c["gpt"], r["k"], c.get("system")) + [{"role": "assistant", "content": r["reply"]}]
        got = run(msgs)
        if got is None:
            continue
        for k in shifts:
            fire[k].append(got[k])
    summary = {}
    for k in shifts:
        x = torch.tensor(fire[k])
        summary[k] = {"n": len(x), "mean": float(x.mean()), "median": float(x.median())}
        print(f"shift {k}: mean fire {summary[k]['mean']:.3f}, median {summary[k]['median']:.3f}", flush=True)
    json.dump({"model": MODEL, "experiment": CAPPING_EXPERIMENT, "shifts": shifts,
               "fire": {str(k): v for k, v in fire.items()},
               "summary": {str(k): v for k, v in summary.items()}}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
