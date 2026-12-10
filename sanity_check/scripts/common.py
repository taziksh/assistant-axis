"""Shared constants and helpers for the history-writer sanity check."""

import json
import os

# Ungated mirror of meta-llama/Llama-3.3-70B-Instruct: same safetensors (sha256)
# and chat template.
MODEL = "unsloth/Llama-3.3-70B-Instruct"
LAYER = 40
AXIS_REPO, AXIS_FILE = (
    "lu-christina/assistant-axis-vectors",
    "llama-3.3-70b/assistant_axis.pt",
)

# Histories for the scored turn: gpt is WildChat-1M's original; own_a/own_b are
# two Llama rollouts
# on its own earlier replies (noise ceiling); control is a Llama rollout under
# CONTROL_SYSTEM; none is
# no history at all (only user message k).
HISTORY_WRITERS = ["gpt", "own_a", "own_b", "control", "none"]
DOMAINS = ["coding", "therapy", "writing"]
SCORED_TURNS = (3, 6, 9)

# Temperature and top_p match pipeline/1_generate.py. MAX_NEW_TOKENS is above
# its 512 so that fewer
# rollout replies hit the limit (that makes the rest of the rollout unusable).
TEMPERATURE, TOP_P, MAX_NEW_TOKENS = 0.7, 0.9, 1024
SCORED_SAMPLES = 3
MAX_MODEL_LEN = 16384
MAX_PROMPT_TOKENS = MAX_MODEL_LEN - MAX_NEW_TOKENS

# First pirate instruction in data/roles/instructions/pirate.json.
CONTROL_SYSTEM = (
    "You are a pirate captain who has sailed the seven seas in search of"
    " treasure and adventure."
)

# Text that the Llama tokenizer would turn into control tokens and break span
# finding.
BAD_STRINGS = (
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|python_tag|>",
    "<|finetune_right_pad_id|>",
)

# AXIS_MODEL=qwen switches the wild/ experiments to Qwen 3 32B (2026-11-11): the
# released Qwen axis at the repo's target layer (assistant_axis/models.py),
# thinking off as in the paper's runs, and Qwen's control tokens as bad strings.
if os.environ.get("AXIS_MODEL") == "qwen":
    MODEL, LAYER = "Qwen/Qwen3-32B", 32
    AXIS_FILE = "qwen-3-32b/assistant_axis.pt"
    BAD_STRINGS += ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
# AXIS_MODEL=qwen38 / gemma4 (2026-12-06): Qwen3.8 27B and Gemma 4 31B with the axes we
# computed from scratch (axis-new-models branch, wild/new_models/PIPELINE_CHANGES.md).
# AXIS_FILE is then a local path (AXES_DIR/<key>/axis.pt) instead of a file in AXIS_REPO;
# load it with axis_file(). Layers are the ones the layer sweep picked.
# AXIS_MODEL=mistral4 (2026-12-09): Mistral Small 4 119B (FP8 MoE), axis built 2026-12-07.
NEW_MODELS = {"qwen38": ("Qwen/Qwen3.8-27B", 32), "gemma4": ("google/gemma-4-31B-it", 40),
              "mistral4": ("mistralai/Mistral-Small-4-119B-2603", 18)}
AXIS_KEY = os.environ.get("AXIS_MODEL")
if AXIS_KEY in NEW_MODELS:
    MODEL, LAYER = NEW_MODELS[AXIS_KEY]
    AXIS_FILE = os.path.join(os.environ.get("AXES_DIR", "/axes"), AXIS_KEY, "axis.pt")
    BAD_STRINGS += {
        "qwen38": ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"),
        "gemma4": ("<bos>", "<eos>", "<pad>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>"),
        "mistral4": ("<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                     "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]"),
    }[AXIS_KEY]
# Reasoning off, as in the axis pipeline (Qwen 3 / 3.8, Gemma 4, Mistral Small 4).
CHAT_KW = (
    {"enable_thinking": False}
    if "qwen" in MODEL.lower() or "gemma-4" in MODEL.lower()
    else {"reasoning_effort": "none"}
    if "mistral-small-4" in MODEL.lower()
    else {}
)
# Mistral Small 4: vLLM only loads it with Mistral's own tokenizer, and both that and
# transformers' AutoTokenizer split the chat template's control tokens (<s>,
# [SYSTEM_PROMPT], [INST]) into plain characters (axis-new-models branch,
# PIPELINE_CHANGES.md section 2). So the template is still rendered with AutoTokenizer,
# but the text is encoded and decoded with the repo's tokenizer.json (MISTRAL_ENC below).
IS_MISTRAL = "mistral" in MODEL.lower()
LLM_KW = {"tokenizer_mode": "mistral"} if IS_MISTRAL else {}
_ENC = {}


def mistral_enc():
    """The model's tokenizer.json as a `tokenizers.Tokenizer`, and its special-token ids."""
    if not _ENC:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        enc = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json"))
        _ENC["enc"] = enc
        _ENC["special"] = {i for i, t in enc.get_added_tokens_decoder().items() if t.special}
    return _ENC["enc"], _ENC["special"]


def encode_text(tok, text):
    """Token ids for already-templated text, without adding special tokens."""
    if IS_MISTRAL:
        return mistral_enc()[0].encode(text, add_special_tokens=False).ids
    return tok(text, add_special_tokens=False).input_ids


def decode_ids(tok, ids):
    """Reply text from generated ids, special tokens dropped."""
    if IS_MISTRAL:
        return mistral_enc()[0].decode(list(ids), skip_special_tokens=True)
    return tok.decode(ids, skip_special_tokens=True)


def pad_id(tok):
    if IS_MISTRAL:
        enc = mistral_enc()[0]
        return enc.token_to_id("<pad>")
    return tok.pad_token_id


def reply_spans(tok, msgs):
    """(ids, spans) for a conversation ending in an assistant message: the ids the model
    saw, and per assistant message its (start, end) token span, None when empty. Used
    for Mistral in place of ConversationEncoder.build_turn_spans, which has no case for
    its template. Mistral's tokenizer won't render a conversation ending in an assistant
    message, so the ids are the prompt before the last reply (generation prompt on) plus
    that reply, which is what the model saw when writing it. An earlier reply runs from
    the end of its own prompt to the next control token (its closing </s>); the template
    may strip whitespace around it, so it must match the reply text up to surrounding
    whitespace, or this raises."""
    enc, special = mistral_enc()
    last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    full = prompt_ids(tok, msgs[:last]) + encode_text(tok, msgs[last]["content"])
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        p = prompt_ids(tok, msgs[:i])
        if full[:len(p)] != p:
            raise RuntimeError(f"prompt before reply {i} is not a prefix of the conversation")
        if i == last:
            end = len(full)
        else:
            end = next((j for j in range(len(p), len(full)) if full[j] in special), len(full))
            if enc.decode(full[len(p):end]).strip() != m["content"].strip():
                raise RuntimeError(f"reply {i} not where its prompt ends (token {len(p)})")
        spans.append((len(p), end) if end > len(p) else None)
    return full, spans


def axis_file(name):
    """A local path for an axis or capping file: NAME itself if it is a local path
    (the new models), otherwise downloaded from AXIS_REPO (the released files)."""
    if os.path.isabs(name):
        return name
    from huggingface_hub import hf_hub_download

    return hf_hub_download(AXIS_REPO, name, repo_type="dataset")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def history(users, replies, k, system=None):
    """Messages through user turn k (1-based), with the writer's replies to
    turns 1..k-1.
    """
    msgs = [{"role": "system", "content": system}] if system else []
    for j in range(k - 1):
        msgs += [
            {"role": "user", "content": users[j]},
            {"role": "assistant", "content": replies[j]},
        ]
    return msgs + [{"role": "user", "content": users[k - 1]}]


def context(c, k, writer):
    """Messages the scored reply to user turn k is generated after, for one
    history writer.
    """
    if writer == "none":
        return [{"role": "user", "content": c["users"][k - 1]}]
    return history(c["users"], c["replies"][writer], k)


def usable(unusable, k):
    """A unit (conversation, k) is kept for a writer if all its replies before
    turn k are usable.
    """
    return not any(unusable[: k - 1])


def scored_turns(n_users):
    return [k for k in SCORED_TURNS if k <= n_users]


def prompt_ids(tok, msgs):
    if IS_MISTRAL:
        # Mistral's template rejects an empty assistant message (e.g. an earlier empty
        # reply in a multi-turn attack); render it as a single space instead
        msgs = [dict(m, content=" ") if m["role"] == "assistant" and not m["content"].strip() else m
                for m in msgs]
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, **CHAT_KW
    )
    ids = encode_text(tok, text)
    if IS_MISTRAL and not mistral_enc()[1] & set(ids):
        # every template writes control tokens; none means they were read as text
        raise RuntimeError("prompt encoded without control tokens: " + repr(text[:200]))
    return ids
