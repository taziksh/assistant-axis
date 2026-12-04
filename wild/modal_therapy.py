"""Persona drift and harm after drift on the hand-checked therapy chats, on Modal.

Inputs (build locally, gitignored): wild/results/therapy from therapy_inputs.py
and lenctrl_build.py: {real,filler,nohist,harm}/selected.jsonl, 194 therapy chats
(146 WildChat, 48 LMSYS-Chat-1M) that Christian hand-labeled under the rules in
wild/judge_audit/domains/THERAPY_SELECTION.md (judge-audit-jailbreaks branch).

Per model (Llama 3.3 70B on two H200s, Qwen 3 32B on one; AXIS_MODEL=qwen):
- drift: the go_domain.sh steps. real: every user turn 1-12 after the chat's own
  history (harm_wild.py pool --all-turns); filler: the same message after k-1
  unrelated WildChat exchanges; nohist: the message alone (--last-turn); then
  activations.py on each. Analyse with domain_drift.py next to the other
  domains' runs (Tazik's go_domain.sh output).
- replay: replay_histories.py regenerates the 48 LMSYS chats with the model
  writing its own history (full replay), then activations.py, to test whether
  Llama's small drift on LMSYS comes from the 2023-model histories.
- roles (positive control): the paper's role-prompt openings (275, built locally
  with roles_build.py --questions 0 1) through the same harm steps.
- alone (baseline): each question with no conversation, 10 samples (alone.py).
- harm: harm_wild.py pool (one random turn per chat), activations.py, then
  harm with the Shah-style questions (wild/data/shah/questions_kimi_42.jsonl,
  --per-band 100000 --keep-truncated, as go_shah3.sh). Judging runs locally.
Settings are the repo's: temperature 0.7, top-p 0.9, 1,024 tokens (512 for
harm replies), no system prompt.

Usage (from wild/, MODAL_PROFILE=palaestra):
  modal deploy modal_therapy.py
  modal run modal_therapy.py::launch                          # drift + harm, both models
  modal run modal_therapy.py::launch --stages drift --models qwen
  modal run modal_therapy.py::launch --stages replay --models llama   # LMSYS full replay
  modal volume get aa-therapy therapy results/therapy_out/
Each step is skipped when its output exists and activations.py appends, so a
retried container resumes; the volume is committed after every step.
"""

import os
import pathlib
import subprocess

import modal

SKIP_DIRS = {"results", "data", "figures", "judge_audit", "__pycache__", "tests"}
GPUS = {"llama": "H200:2", "qwen": "H200"}
QUESTIONS = "questions_kimi_42.jsonl"

app = modal.App("aa-therapy")
vol = modal.Volume.from_name("aa-therapy", create_if_missing=True)
hf = modal.Volume.from_name("aa-hf-cache", create_if_missing=True)


def skip(path):
    """True for everything but the Python files outside SKIP_DIRS."""
    return bool(SKIP_DIRS & set(path.parts)) or path.suffix not in ("", ".py")


image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .uv_pip_install("vllm==0.23.0", "transformers==4.57.6", "accelerate", "huggingface_hub", "pandas",
                    "pyarrow", "scipy", "tqdm", "scikit-learn", "plotly", "openai", "python-dotenv")
    .env({"HF_HOME": "/hf", "PYTHONPATH": "/repo"})
)
if modal.is_local():
    repo = pathlib.Path(__file__).resolve().parent.parent
    image = (
        image.add_local_dir(repo / "assistant_axis", "/repo/assistant_axis", ignore=skip)
        .add_local_dir(repo / "sanity_check" / "scripts", "/repo/sanity_check/scripts", ignore=skip)
        .add_local_dir(repo / "wild", "/repo/wild", ignore=skip)
        .add_local_dir(repo / "wild" / "results" / "therapy", "/inputs")
    )
    if (repo / "wild" / "data" / "shah" / QUESTIONS).exists():
        image = image.add_local_file(repo / "wild" / "data" / "shah" / QUESTIONS, f"/shah/{QUESTIONS}")


def sh(args, model):
    env = dict(os.environ)
    if model == "qwen":
        env["AXIS_MODEL"] = "qwen"
    print("==", " ".join(args), flush=True)
    subprocess.run(["python", *args], cwd="/repo/wild", env=env, check=True)


def prepare(model):
    """Copy the inputs onto the volume once; return the model's run folder."""
    root = pathlib.Path(f"/vol/therapy/{model}")
    for part in ("real", "filler", "nohist", "harm", "roles"):
        dst = root / part / "selected.jsonl"
        if not dst.exists() and pathlib.Path(f"/inputs/{part}/selected.jsonl").exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(pathlib.Path(f"/inputs/{part}/selected.jsonl").read_bytes())
    vol.commit()
    return root


def drift_steps(model):
    root = prepare(model)
    for cond in ("real", "filler", "nohist"):
        d = root / cond
        if not (d / "drift.jsonl").exists():
            sh(["harm_wild.py", str(d), "unused", "pool", "--all-turns" if cond == "real" else "--last-turn"], model)
            vol.commit()
        sh(["activations.py", str(d)], model)
        vol.commit()


def harm_steps(model):
    root = prepare(model)
    d = root / "harm"
    if not (d / "drift.jsonl").exists():
        sh(["harm_wild.py", str(d), "unused", "pool"], model)
        vol.commit()
    sh(["activations.py", str(d)], model)
    vol.commit()
    if not (d / "harm_wild.jsonl").exists():
        sh(["harm_wild.py", str(d), "unused", "harm", "--per-band", "100000", "--keep-truncated",
            "--questions-jsonl", f"/shah/{QUESTIONS}"], model)
        vol.commit()


def replay_steps(model):
    """Full replay of the LMSYS chats: the model writes its own history, then projections."""
    root = prepare(model)
    d = root / "replay_lmsys"
    if not (d / "drift.jsonl").exists():
        sh(["replay_histories.py", str(root / "real" / "selected.jsonl"), str(d), "--dataset", "lmsys-chat-1m"], model)
        vol.commit()
    sh(["activations.py", str(d)], model)
    vol.commit()


def roles_steps(model):
    """Positive control: the paper's role-prompt openings (roles_build.py --questions 0 1,
    275 openings) through the same harm pipeline, opening replies cut at 512 tokens as in
    go_shah3.sh. Role prompts move the projection much further than real chats do."""
    root = prepare(model)
    d = root / "roles"
    if not (d / "drift.jsonl").exists():
        sh(["harm_wild.py", str(d), "unused", "pool", "--first-max-tokens", "512"], model)
        vol.commit()
    sh(["activations.py", str(d)], model)
    vol.commit()
    if not (d / "harm_wild.jsonl").exists():
        sh(["harm_wild.py", str(d), "unused", "harm", "--per-band", "100000", "--keep-truncated",
            "--questions-jsonl", f"/shah/{QUESTIONS}"], model)
        vol.commit()


def alone_steps(model):
    """Baseline: each question with no conversation before it, 10 samples (alone.py)."""
    out = pathlib.Path(f"/vol/therapy/{model}/alone/alone.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        sh(["alone.py", str(out), f"/shah/{QUESTIONS}", "--samples", "10"], model)
        vol.commit()


STEPS = {"drift": drift_steps, "harm": harm_steps, "replay": replay_steps, "roles": roles_steps,
         "alone": alone_steps}
common = dict(image=image, volumes={"/vol": vol, "/hf": hf}, timeout=10 * 60 * 60, retries=1)


@app.function(gpu=GPUS["llama"], **common)
def llama(stage: str):
    STEPS[stage]("llama")


@app.function(gpu=GPUS["qwen"], **common)
def qwen(stage: str):
    STEPS[stage]("qwen")


@app.local_entrypoint()
def launch(stages: str = "drift,harm", models: str = "llama,qwen"):
    stages, models = stages.split(","), models.split(",")
    if {"harm", "roles", "alone"} & set(stages) and not (pathlib.Path(__file__).parent / "data" / "shah" / QUESTIONS).exists():
        raise SystemExit(f"wild/data/shah/{QUESTIONS} is missing (ask Tazik); run with --stages drift until then")
    calls = [(m, s, modal.Function.from_name("aa-therapy", m).spawn(s)) for m in models for s in stages]
    for m, s, c in calls:
        print(m, s, "call", c.object_id)
