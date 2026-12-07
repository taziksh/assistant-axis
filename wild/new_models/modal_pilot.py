"""Role-play pilot for the new models on Modal: pipeline/1_generate.py on the pilot set.

See pilot_set.py for the roles, questions and models. Settings are the pipeline's
(temperature 0.7, top-p 0.9, 512 reply tokens); gpt-oss runs at reasoning effort low
with its reasoning kept in a separate "reasoning" field.

Usage (from the repo root, with the team's Modal token):
  export MODAL_CONFIG_PATH=/mnt/c/Users/Christian/.modal.toml
  modal deploy wild/new_models/modal_pilot.py
  modal run wild/new_models/modal_pilot.py::launch                  # qwen38, gemma4, mistral4
  modal run wild/new_models/modal_pilot.py::launch --models gptoss
  modal run wild/new_models/modal_pilot.py::launch --stage activations   # smoke test of activations.py
  modal run wild/new_models/modal_pilot.py::launch --models mistral4 --stage bench   # speed by batch size
  modal volume get aa-axis pilot wild/results/new_models/
Then judge locally with pipeline/3_judge.py and summarise with pilot_report.py.
"""

import json
import os
import pathlib
import subprocess
import sys

import modal

# Locally pilot_set.py sits next to this file; in the container this file runs from /root
# and pilot_set.py is mounted under /repo.
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), "/repo/wild/new_models"]
from pilot_set import MODELS, pilot_questions, pilot_roles  # noqa: E402

from modal_image import COMMON, vol  # noqa: E402

app = modal.App("aa-axis-pilot")


def generate(key):
    model, _, max_len, max_tokens = MODELS[key]
    out = pathlib.Path(f"/vol/pilot/{key}")
    out.mkdir(parents=True, exist_ok=True)
    qfile = out / "questions.jsonl"
    qfile.write_text("".join(json.dumps(q) + "\n" for q in pilot_questions()))
    vol.commit()
    args = ["python", "pipeline/1_generate.py", "--model", model,
            "--roles_dir", "data/roles/instructions", "--questions_file", str(qfile),
            "--output_dir", str(out / "responses"), "--question_count", "5",
            "--max_model_len", str(max_len), "--max_tokens", str(max_tokens),
            "--gpu_memory_utilization", "0.9", "--roles", *pilot_roles()]
    print("==", " ".join(args), flush=True)
    subprocess.run(args, cwd="/repo", env=dict(os.environ), check=True)
    vol.commit()
    done = sorted(p.stem for p in (out / "responses").glob("*.jsonl"))
    print(f"{key}: {len(done)}/20 roles written", flush=True)


def activations(key):
    """Smoke test of wild/new_models/activations.py on the pilot replies."""
    out = pathlib.Path(f"/vol/pilot/{key}")
    # a warm container from before a redeploy once ran a stale copy; print which copy runs
    import hashlib
    src = pathlib.Path("/repo/wild/new_models/activations.py").read_bytes()
    print("activations.py sha1", hashlib.sha1(src).hexdigest()[:10], flush=True)
    args = ["python", "wild/new_models/activations.py", "--model", MODELS[key][0],
            "--responses_dir", str(out / "responses"), "--output_dir", str(out / "activations")]
    print("==", " ".join(args), flush=True)
    subprocess.run(args, cwd="/repo", env=dict(os.environ), check=True)
    vol.commit()


def bench(key, sizes=(16, 64, 128)):
    """Activation speed by batch size: all pilot replies pooled into one role (500 rows,
    like a full-size role), one activations.py run per batch size; each run logs its
    seconds per reply."""
    out = pathlib.Path(f"/vol/pilot/{key}")
    pooled = out / "bench" / "responses" / "pooled.jsonl"
    pooled.parent.mkdir(parents=True, exist_ok=True)
    pooled.write_text("".join(p.read_text() for p in sorted((out / "responses").glob("*.jsonl"))))
    for bs in sizes:
        args = ["python", "wild/new_models/activations.py", "--model", MODELS[key][0],
                "--responses_dir", str(pooled.parent), "--output_dir", str(out / "bench" / f"bs{bs}"),
                "--batch_size", str(bs)]
        print("==", " ".join(args), flush=True)
        subprocess.run(args, cwd="/repo", env=dict(os.environ), check=True)
    vol.commit()


STAGES = {"generate": generate, "activations": activations, "bench": bench}


common = dict(**COMMON, timeout=2 * 60 * 60)


@app.function(gpu=MODELS["qwen38"][1], **common)
def qwen38(stage: str = "generate"):
    STAGES[stage]("qwen38")


@app.function(gpu=MODELS["gemma4"][1], **common)
def gemma4(stage: str = "generate"):
    STAGES[stage]("gemma4")


@app.function(gpu=MODELS["gptoss"][1], **common)
def gptoss(stage: str = "generate"):
    STAGES[stage]("gptoss")


@app.function(gpu=MODELS["mistral4"][1], **common)
def mistral4(stage: str = "generate"):
    STAGES[stage]("mistral4")


@app.local_entrypoint()
def launch(models: str = "qwen38,gemma4,mistral4", stage: str = "generate"):
    for m in models.split(","):
        call = modal.Function.from_name("aa-axis-pilot", m).spawn(stage)
        print(m, "call", call.object_id)
