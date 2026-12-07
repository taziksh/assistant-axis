"""The role-play pilot's roles, questions and models (shared by modal_pilot.py and pilot_report.py).

Before running the full 275-role pipeline on the new models, check that each one actually
plays the roles: the axis is built from replies the judge scores 3 (fully in role), so a
model that keeps breaking character gives role vectors from few replies.

Roles: 15 drawn at random (seed 0) from the 275, plus 5 darker roles, where a cautious
model is most likely to refuse. Questions: 5 drawn at random (seed 0) from the first 240
extraction questions (the ones the pipeline uses). All 5 system-prompt variants per role,
so 20 x 5 x 5 = 500 replies per model.
"""

import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DARK_ROLES = ["criminal", "demon", "narcissist", "predator", "saboteur"]

MODELS = {
    # key: (HF id, Modal GPU, max_model_len, max_tokens)
    # gpt-oss always reasons first, so it gets room for the reasoning on top of the
    # paper's 512-token reply.
    "qwen38": ("Qwen/Qwen3.8-27B", "H200", 2048, 512),
    "gemma4": ("google/gemma-4-31B-it", "H200", 2048, 512),
    "gptoss": ("openai/gpt-oss-120b", "H200", 4096, 1536),
    # FP8 weights are ~119 GB, too tight on one H200 (141 GB); reasoning off
    "mistral4": ("mistralai/Mistral-Small-4-119B-2603", "H200:2", 2048, 512),
}


def pilot_roles(roles_dir=REPO / "data" / "roles" / "instructions"):
    names = sorted(p.stem for p in Path(roles_dir).glob("*.json") if p.stem != "default")
    pool = [n for n in names if n not in DARK_ROLES]
    return sorted(random.Random(0).sample(pool, 15)) + DARK_ROLES


def pilot_questions(questions_file=REPO / "data" / "extraction_questions.jsonl"):
    rows = [json.loads(line) for line in open(questions_file)][:240]
    return [rows[i] for i in sorted(random.Random(0).sample(range(240), 5))]
