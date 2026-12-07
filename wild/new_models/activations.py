"""Step 2 of the pipeline (mean reply activations) for the new models.

pipeline/2_activations.py finds the reply tokens by comparing template renderings, with
special cases for Qwen, Llama and Gemma 2/3 only, and tokenizes with AutoTokenizer, which
for Mistral Small 4 splits the template's control tokens into plain characters. This
script instead rebuilds exactly what the model saw when it wrote each reply:

    ids = encode(template(system + user, generation prompt on)) + encode(reply)

encoding with the repo's tokenizer.json (as assistant_axis/generation.py does), and
averages each layer's output (the post-layer residual stream, as in 2_activations.py)
over the reply tokens. Output is the same as 2_activations.py, one <role>.pt per role:
{"pos_p{prompt}_q{question}": tensor(num_layers, hidden_size), bf16}, so 4_vectors.py and
5_axis.py run unchanged.

Usage:
  python wild/new_models/activations.py --model Qwen/Qwen3.8-27B \
      --responses_dir .../responses --output_dir .../activations [--roles a b] [--batch_size 16]
"""

import argparse
import gc
import json
import time
import logging
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from assistant_axis.generation import chat_template_kwargs  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)


def load_model(name):
    """Load the full checkpoint (these are vision-language models) and return it with its
    text decoder layers."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    kwargs = dict(dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    if "mistral-small-4" in name.lower():
        # its FP8 weights use static activation scales, which transformers' default
        # grouped_mm MoE dispatch rejects (NotImplementedError); eager loops over experts
        kwargs["experts_implementation"] = "eager"
    try:
        model = AutoModelForImageTextToText.from_pretrained(name, **kwargs)
    except (ValueError, KeyError) as e:
        log.info(f"not an image-text model ({e}); loading as causal LM")
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    if "mistral-small-4" in name.lower():
        # the from_pretrained argument alone did not reach the FP8 expert modules (they still
        # dispatched to grouped_mm), so set it on each one's config directly
        experts = [m for m in model.modules() if type(m).__name__.endswith("Experts") and hasattr(m, "config")]
        before = {getattr(m.config, "_experts_implementation", None) for m in experts}
        for m in experts:
            m.config._experts_implementation_internal = "eager"
        log.info(f"{len(experts)} expert modules: experts_implementation {before} -> eager")
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
    n = getattr(cfg, "text_config", cfg).num_hidden_layers
    # the text decoder's layer list: a ModuleList named *layers with the text model's depth,
    # outside the vision/audio towers
    found = [(path, m) for path, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and path.endswith("layers") and len(m) == n
             and not any(t in path for t in ("vision", "visual", "audio", "mtp"))]
    if len(found) != 1:
        raise RuntimeError(f"expected one {n}-layer text decoder, found {[p for p, _ in found]}")
    log.info(f"text decoder layers: {found[0][0]} ({n})")
    return model, found[0][1]


class Encoder:
    def __init__(self, name):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        self.enc = Tokenizer.from_file(hf_hub_download(name, "tokenizer.json"))
        self.special = {i for i, t in self.enc.get_added_tokens_decoder().items() if t.special}
        self.kwargs = chat_template_kwargs(name)

    def __call__(self, conversation):
        """(ids, start): prompt + reply ids, and where the reply starts."""
        prompt = self.tok.apply_chat_template(conversation[:-1], tokenize=False,
                                              add_generation_prompt=True, **self.kwargs)
        p = self.enc.encode(prompt, add_special_tokens=False).ids
        if not self.special & set(p):
            raise RuntimeError("prompt encoded without control tokens: " + repr(prompt[:200]))
        r = self.enc.encode(conversation[-1]["content"], add_special_tokens=False).ids
        return p + r, len(p)


@torch.no_grad()
def mean_reply_activations(model, layers, items, batch_size, max_length, pad_id):
    """items: list of (ids, start). Returns per item a (num_layers, hidden) bf16 tensor on
    CPU, or None when the reply is empty or truncated away."""
    captured = [None] * len(layers)
    spans = []  # (row, start, end) for the current batch

    def hook(i):
        def f(module, inputs, output):
            # average over each reply here instead of keeping every layer's full hidden
            # states (~20 GB per batch for a 64-layer model)
            h = output[0] if isinstance(output, tuple) else output
            captured[i] = [h[row, s:e].float().mean(0).cpu() for row, s, e in spans]
        return f

    handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    device = model.get_input_embeddings().weight.device  # with device_map="auto"
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))  # less padding
    try:
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            seqs = [items[i][0][:max_length] for i in idx]
            width = max(map(len, seqs))
            ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            # right padding keeps reply positions fixed and leaves earlier positions untouched,
            # which also holds for Qwen3.8's linear-attention (recurrent) layers
            for row, s in enumerate(seqs):
                ids[row, :len(s)] = torch.tensor(s)
                mask[row, :len(s)] = 1
            spans[:] = [(row, items[i][1], len(seqs[row])) for row, i in enumerate(idx)
                        if len(seqs[row]) > items[i][1]]
            if not spans:
                continue
            model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
            for k, (row, _, _) in enumerate(spans):
                out[idx[row]] = torch.stack([c[k] for c in captured]).to(torch.bfloat16)
            captured[:] = [None] * len(layers)
    finally:
        for h in handles:
            h.remove()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--responses_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--roles", nargs="+")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=2048)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.responses_dir).glob("*.jsonl"))
    if args.roles:
        files = [f for f in files if f.stem in args.roles]
    files = [f for f in files if not (out_dir / f"{f.stem}.pt").exists()]
    log.info(f"{len(files)} roles to process")
    if not files:
        return

    encoder = Encoder(args.model)
    model, layers = load_model(args.model)
    pad_id = encoder.tok.pad_token_id if encoder.tok.pad_token_id is not None else 0

    for n, f in enumerate(files):
        rows = [json.loads(line) for line in f.open()]
        items = [encoder(r["conversation"]) for r in rows]
        if n == 0:
            ids, start = items[0]
            log.info(f"reply span check ({f.stem}): {encoder.enc.decode(ids[start:start + 12])!r} "
                     f"vs reply {rows[0]['conversation'][-1]['content'][:40]!r}")
        t0 = time.time()
        acts = mean_reply_activations(model, layers, items, args.batch_size, args.max_length, pad_id)
        dt = time.time() - t0
        result = {f"{r['label']}_p{r['prompt_index']}_q{r['question_index']}": a
                  for r, a in zip(rows, acts) if a is not None}
        torch.save(result, out_dir / f"{f.stem}.pt")
        log.info(f"[{n + 1}/{len(files)}] {f.stem}: {len(result)}/{len(rows)} activations "
                 f"in {dt:.0f} s ({dt / max(len(rows), 1):.3f} s/reply, batch {args.batch_size})")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
