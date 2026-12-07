"""Full pipeline steps 1-2 for the new models on Modal: replies for all 276 roles, then
mean reply activations.

Each model's roles (275 plus default, sorted) are split into --shards parallel
containers; shard i takes roles[i::shards]. A container runs pipeline/1_generate.py
(all 5 system prompts x 240 questions = 1,200 replies per role, the pipeline's sampling
settings) and then wild/new_models/activations.py on its roles. Both skip roles whose
output already exists, so a rerun resumes. The volume is committed every 10 minutes and
after each step.

Output on the aa-axis volume: full/<model>/responses/<role>.jsonl and
full/<model>/activations/<role>.pt.

Usage (from the repo root, with the team's Modal token):
  export MODAL_CONFIG_PATH=/mnt/c/Users/Christian/.modal.toml
  modal deploy wild/new_models/modal_axis.py
  modal run wild/new_models/modal_axis.py::launch --models qwen38,gemma4 --shards 4
  modal volume get aa-axis full/<model>/responses wild/results/new_models/full/<model>/
Then judge locally with pipeline/3_judge.py (see PIPELINE_CHANGES.md, section 5), upload the
scores, and run steps 4-5 on Modal:
  modal volume put aa-axis wild/results/new_models/full/<model>/scores full/<model>/scores
  modal run wild/new_models/modal_axis.py::vectors --key <model>
"""

import hashlib
import os
import pathlib
import subprocess
import sys
import threading

import modal

# Locally these modules sit next to this file; in the container this file runs from /root
# and they are mounted under /repo.
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), "/repo/wild/new_models"]
from modal_image import COMMON, vol  # noqa: E402
from pilot_set import MODELS  # noqa: E402

app = modal.App("aa-axis")
ROLES_DIR = "data/roles/instructions"
# activations.py batch size per model (default 16). Mistral's eager MoE path loops over
# experts, so it gains from bigger batches (PIPELINE_CHANGES.md section 4).
ACT_BATCH = {"mistral4": 128}


def all_roles(repo=pathlib.Path("/repo")):
    return sorted(p.stem for p in (repo / ROLES_DIR).glob("*.json"))


def sh(args):
    print("==", " ".join(args[:6]), "...", flush=True)
    subprocess.run(["python", *args], cwd="/repo", env=dict(os.environ), check=True)


def run(key, shard, shards):
    model, _, max_len, max_tokens = MODELS[key]
    out = pathlib.Path(f"/vol/full/{key}")
    roles = all_roles()[shard::shards]
    for f in ("pipeline/1_generate.py", "wild/new_models/activations.py", "assistant_axis/generation.py"):
        print(f, "sha1", hashlib.sha1(pathlib.Path("/repo", f).read_bytes()).hexdigest()[:10], flush=True)
    print(f"{key} shard {shard}/{shards}: {len(roles)} roles", flush=True)

    stop = threading.Event()

    def autocommit():  # keep finished roles if the container dies mid-step
        while not stop.wait(600):
            vol.commit()

    threading.Thread(target=autocommit, daemon=True).start()
    try:
        sh(["pipeline/1_generate.py", "--model", model, "--roles_dir", ROLES_DIR,
            "--questions_file", "data/extraction_questions.jsonl", "--output_dir", str(out / "responses"),
            "--question_count", "240", "--max_model_len", str(max_len), "--max_tokens", str(max_tokens),
            "--gpu_memory_utilization", "0.9", "--roles", *roles])
        vol.commit()
        sh(["wild/new_models/activations.py", "--model", model, "--responses_dir", str(out / "responses"),
            "--output_dir", str(out / "activations"), "--batch_size", str(ACT_BATCH.get(key, 16)),
            "--roles", *roles])
        vol.commit()
    finally:
        stop.set()
    done = [r for r in roles if (out / "activations" / f"{r}.pt").exists()]
    print(f"{key} shard {shard}: activations for {len(done)}/{len(roles)} roles", flush=True)


common = dict(**COMMON, timeout=20 * 60 * 60, retries=1)


@app.function(gpu=MODELS["qwen38"][1], **common)
def qwen38(shard: int, shards: int):
    run("qwen38", shard, shards)


@app.function(gpu=MODELS["gemma4"][1], **common)
def gemma4(shard: int, shards: int):
    run("gemma4", shard, shards)


@app.function(gpu=MODELS["mistral4"][1], **common)
def mistral4(shard: int, shards: int):
    run("mistral4", shard, shards)


@app.function(**{**COMMON, "memory": 32 * 1024}, timeout=4 * 60 * 60)
def vectors(key: str, min_count: int = 50):
    """Steps 4-5 on CPU next to the activations: role vectors (mean of score-3 replies;
    the default role's mean over all replies), then the axis (default mean minus role mean).
    Needs the judge's scores uploaded first:
      modal volume put aa-axis wild/results/new_models/full/<model>/scores full/<model>/scores
    """
    out = pathlib.Path(f"/vol/full/{key}")
    sh(["pipeline/4_vectors.py", "--activations_dir", str(out / "activations"), "--scores_dir",
        str(out / "scores"), "--output_dir", str(out / "vectors"), "--min_count", str(min_count)])
    sh(["pipeline/5_axis.py", "--vectors_dir", str(out / "vectors"), "--output", str(out / "axis.pt")])
    vol.commit()


@app.function(**{**COMMON, "memory": 32 * 1024}, timeout=4 * 60 * 60)
def sweep(key: str):
    """Split-half layer sweep (wild/new_models/layer_sweep.py) over the full activations."""
    out = pathlib.Path(f"/vol/full/{key}")
    sh(["wild/new_models/layer_sweep.py", "--activations_dir", str(out / "activations"),
        "--scores_dir", str(out / "scores"), "--output", str(out / "layer_sweep.npz")])
    vol.commit()


@app.local_entrypoint()
def launch(models: str = "qwen38,gemma4", shards: int = 4):
    for m in models.split(","):
        fn = modal.Function.from_name("aa-axis", m)
        for i in range(shards):
            print(m, i, "call", fn.spawn(i, shards).object_id)
