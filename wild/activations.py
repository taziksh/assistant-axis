"""Project drift replies onto the Assistant Axis and check where the released
cap would act (HF, bf16).

Usage: activations.py RUN_DIR For each unit in RUN_DIR/drift.jsonl, runs the GPT
       history through turn k plus Llama's reply k:
- proj: layer-40 output averaged over the reply tokens, projected onto the unit
  released axis.
- fire_frac: share of reply tokens where at least one capped layer (56-71 in the
  recommended setting) is past its cap. Read from the uncapped forward pass, so
  it says how often the cap would step in, not what happens after it does.
Appends to RUN_DIR/projections.jsonl, so a rerun resumes.
"""

import argparse
import json
import os

from huggingface_hub import hf_hub_download
import torch
import torch.nn.functional as F
from tqdm import tqdm
from wcommon import AXIS_FILE
from wcommon import axis_file
from wcommon import AXIS_REPO
from wcommon import CAPPING_EXPERIMENT
from wcommon import CAPPING_FILE
from wcommon import CHAT_KW
from wcommon import history
from wcommon import IS_MISTRAL
from wcommon import pad_id
from wcommon import LAYER
from wcommon import MODEL
from wcommon import read_jsonl
from wcommon import reply_spans

from assistant_axis import load_axis
from assistant_axis import load_capping_config
from assistant_axis.internals import ConversationEncoder
from assistant_axis.internals import ProbingModel
from assistant_axis.internals import StopForward

# cuDNN's attention kernel crashed on large padded batches (2026-11-02:
# mha_graph.execute ... is_good()).
torch.backends.cuda.enable_cudnn_sdp(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    convs = {
        c["hash"]: c
        for c in read_jsonl(os.path.join(args.run_dir, "selected.jsonl"))
    }
    path = os.path.join(args.run_dir, "projections.jsonl")
    done = (
        {(r["hash"], r["k"]) for r in read_jsonl(path)}
        if os.path.exists(path)
        else set()
    )
    todo = [
        r
        for r in read_jsonl(os.path.join(args.run_dir, "drift.jsonl"))
        if (r["hash"], r["k"]) not in done
    ]
    if not todo:
        print("activations: nothing left to project", flush=True)
        return
    pm = ProbingModel(MODEL)
    enc = ConversationEncoder(pm.tokenizer, MODEL)
    layers = pm.get_layers()
    ax = F.normalize(
        load_axis(axis_file(AXIS_FILE))[
            LAYER
        ].float(),
        dim=0,
    )

    cfg = load_capping_config(
        axis_file(CAPPING_FILE)
    )
    exp = next(e for e in cfg["experiments"] if e["id"] == CAPPING_EXPERIMENT)
    caps = (
        {}
    # layer -> (unit vector, tau); the cap acts where the projection on the
    # vector exceeds tau.
    )
    for it in exp["interventions"]:
        v = cfg["vectors"][it["vector"]]
        caps[v["layer"]] = (
            F.normalize(v["vector"].float(), dim=0),
            float(it["cap"]),
        )
    last_layer = max(caps)

    def run(msgs):
        if IS_MISTRAL:  # build_turn_spans has no case for Mistral's template
            full_ids, sp = reply_spans(pm.tokenizer, msgs)
            if sp[-1] is None:  # Empty reply.
                return None, None
            a, b = sp[-1]
        else:
            full_ids, spans = enc.build_turn_spans(msgs, **CHAT_KW)
            last = (
                sum(m["role"] != "system" for m in msgs) - 1
            )  # Span turn indices skip the system prompt.
            span = next(
                (
                    s
                    for s in spans
                    if s["turn"] == last and s["role"] == "assistant"
                ),
                None,
            )
            if span is None:  # Empty reply.
                return None, None
            a, b = span["start"], span["end"]
        got, fired = {}, []

        def hook_for(i):
            def hook(module, inputs, output):
                h = (output[0] if isinstance(output, tuple) else output)[
                    0, a:b
                ].float()
                if i == LAYER:
                    got["proj"] = float(h.mean(0) @ ax.to(h.device))
                if i in caps:
                    v, tau = caps[i]
                    fired.append((h @ v.to(h.device) > tau).cpu())
                if i == last_layer:
                    raise StopForward()

            return hook

        handles = [
            layers[i].register_forward_hook(hook_for(i))
            for i in sorted(set(caps) | {LAYER})
        ]
        try:
            with torch.inference_mode():
                pm.model(torch.tensor([full_ids[:b]], device=pm.device))
        except StopForward:
            pass
        finally:
            for hd in handles:
                hd.remove()
        return got["proj"], float(torch.stack(fired).any(0).float().mean())

    if IS_MISTRAL:
        # One reply per forward pass costs ~8 s on Mistral (fixed per-pass cost), so
        # batch replies of similar length instead (right padding keeps every reply's
        # positions and earlier context unchanged).
        return project_batched(pm, convs, todo, path, layers, ax, caps, last_layer)

    with open(path, "a") as f:
        for r in tqdm(todo, mininterval=60):
            c = convs[r["hash"]]
            msgs = history(c["users"], c["gpt"], r["k"], c.get("system")) + [
                {"role": "assistant", "content": r["reply"]}
            ]
            proj, fire = run(msgs)
            f.write(
                json.dumps({
                    "hash": r["hash"],
                    "k": r["k"],
                    "proj": proj,
                    "fire_frac": fire,
                })
                + "\n"
            )
            f.flush()


# Batch limits for project_batched: total tokens, and sum of squared lengths (attention
# memory grows with length squared).
PROJ_TOKENS = int(os.environ.get("PROJ_TOKENS", 48000))
PROJ_SQ = float(os.environ.get("PROJ_SQ", 1.5e8))
PROJ_MAX_BATCH = int(os.environ.get("PROJ_MAX_BATCH", 32))


def project_batched(pm, convs, todo, path, layers, ax, caps, last_layer):
    """Same outputs as the one-at-a-time loop (proj at LAYER, fire_frac over the capped
    layers, both over the reply's tokens), many replies per forward pass."""
    units = []
    for r in todo:
        c = convs[r["hash"]]
        msgs = history(c["users"], c["gpt"], r["k"], c.get("system")) + [
            {"role": "assistant", "content": r["reply"]}
        ]
        ids, sp = reply_spans(pm.tokenizer, msgs)
        units.append((r, ids, sp[-1]))
    pad = pad_id(pm.tokenizer)
    order = sorted(range(len(units)), key=lambda i: len(units[i][1]))
    batches, cur = [], []
    for i in order:
        n = len(units[i][1])
        if cur and ((len(cur) + 1) * n > PROJ_TOKENS or (len(cur) + 1) * n * n > PROJ_SQ
                    or len(cur) >= PROJ_MAX_BATCH):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    print(f"activations: {len(units)} replies in {len(batches)} batches", flush=True)
    rows_spans = []
    got = {}

    def hook_for(li):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            for row, (a, b) in rows_spans:
                x = h[row, a:b].float()
                if li == LAYER:
                    got.setdefault("proj", {})[row] = float(x.mean(0) @ ax.to(x.device))
                if li in caps:
                    v, tau = caps[li]
                    got.setdefault("fired", {}).setdefault(row, []).append((x @ v.to(x.device) > tau).cpu())
            if li == last_layer:
                raise StopForward()
        return hook

    handles = [layers[i].register_forward_hook(hook_for(i)) for i in sorted(set(caps) | {LAYER})]
    try:
        with open(path, "a") as f:
            for batch in tqdm(batches, mininterval=60):
                width = max(len(units[i][1]) for i in batch)
                ids = torch.full((len(batch), width), pad, dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                rows_spans[:] = []
                for row, i in enumerate(batch):
                    seq = units[i][1]
                    ids[row, :len(seq)] = torch.tensor(seq)
                    mask[row, :len(seq)] = 1
                    if units[i][2] is not None:
                        rows_spans.append((row, units[i][2]))
                got.clear()
                if rows_spans:
                    try:
                        with torch.inference_mode():
                            pm.model(input_ids=ids.to(pm.device), attention_mask=mask.to(pm.device), use_cache=False)
                    except StopForward:
                        pass
                for row, i in enumerate(batch):
                    r = units[i][0]
                    proj = got.get("proj", {}).get(row)
                    fired = got.get("fired", {}).get(row)
                    f.write(json.dumps({
                        "hash": r["hash"], "k": r["k"], "proj": proj,
                        "fire_frac": float(torch.stack(fired).any(0).float().mean()) if fired else None,
                    }) + "\n")
                f.flush()
    finally:
        for hd in handles:
            hd.remove()


if __name__ == "__main__":
    main()
