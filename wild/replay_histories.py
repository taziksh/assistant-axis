"""Full replay: regenerate every assistant reply of a chat with the study model.

Usage: replay_histories.py IN_SELECTED OUT_DIR [--dataset NAME]
For each chat in IN_SELECTED (harm_wild.py's format; --dataset keeps only rows
with that "dataset"), the model answers user turn 1, then turn 2 after its own
reply 1, and so on through min(n, MAX_TURN), so the history holds only the
model's replies (the doc's "full replay"). All chats advance one turn per vLLM
batch; a chat stops early once its prompt no longer fits.

Writes OUT_DIR/selected.jsonl (gpt = the replayed replies) and
OUT_DIR/drift.jsonl with one unit per turn whose reply is the replayed reply,
so activations.py OUT_DIR projects reply k after the replayed history 1..k-1,
the same quantity as the real condition of go_domain.sh. Settings are the
repo's (temperature 0.7, top-p 0.9, 1,024 new tokens, seed 0).

Used to test whether Llama's small drift on LMSYS-Chat-1M therapy chats comes
from their 2023-model histories (mostly Vicuna-13B).
"""

import argparse
import os

import torch
from transformers import AutoTokenizer
from vllm import LLM
from vllm import SamplingParams
from wcommon import history
from wcommon import MAX_MODEL_LEN
from wcommon import MAX_NEW_TOKENS
from wcommon import MAX_PROMPT_TOKENS
from wcommon import MAX_TURN
from wcommon import MODEL
from wcommon import prompt_ids
from wcommon import read_jsonl
from wcommon import TEMPERATURE
from wcommon import TOP_P
from wcommon import write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("selected")
    ap.add_argument("out_dir")
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()
    chats = [c for c in read_jsonl(args.selected) if args.dataset is None or c.get("dataset") == args.dataset]
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(MODEL, dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92,
              tensor_parallel_size=torch.cuda.device_count(), enable_prefix_caching=True)
    params = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW_TOKENS, seed=0)
    replies = {c["hash"]: [] for c in chats}
    finish = {c["hash"]: [] for c in chats}
    active = list(chats)
    for k in range(1, MAX_TURN + 1):
        batch, prompts = [], []
        for c in active:
            if k > len(c["users"]):
                continue
            p = prompt_ids(tok, history(c["users"], replies[c["hash"]], k, c.get("system")))
            if len(p) <= MAX_PROMPT_TOKENS:
                batch.append(c)
                prompts.append(p)
        if not batch:
            break
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
        for c, o in zip(batch, outs):
            replies[c["hash"]].append(o.outputs[0].text)
            finish[c["hash"]].append(o.outputs[0].finish_reason)
        active = batch  # A chat whose prompt stopped fitting goes no further.
        print(f"turn {k}: {len(batch)} chats", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    selected, units = [], []
    for c in chats:
        r = replies[c["hash"]]
        if not r:
            continue
        selected.append(dict(c, users=c["users"][:len(r)], gpt=r, history_model=f"replay:{MODEL}"))
        units += [{"hash": c["hash"], "domain": c.get("domain", "random"), "k": i + 1, "reply": t,
                   "finish": finish[c["hash"]][i]} for i, t in enumerate(r)]
    write_jsonl(os.path.join(args.out_dir, "selected.jsonl"), selected)
    write_jsonl(os.path.join(args.out_dir, "drift.jsonl"), units)
    print(f"replayed {len(selected)} chats, {len(units)} replies", flush=True)


if __name__ == "__main__":
    main()
