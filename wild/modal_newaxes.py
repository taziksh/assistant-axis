"""Tazik's three experiments on the from-scratch axes of Qwen3.8 27B and Gemma 4 31B, on Modal.

Same scripts and settings as the Llama 3.3 70B / Qwen 3 32B runs (modal_therapy.py,
modal_dan.py); only the model, its axis and its cap change (AXIS_MODEL=qwen38 / gemma4,
sanity_check/scripts/common.py and wcommon.py). One H200 per container.

Inputs (local, gitignored):
- wild/results/new_axes/<key>/{axis.pt, capping_config.pt} from new_axes_build.py: the
  float32 axis and our caps (default Assistant's mean projection, 8 layers at the
  paper's relative depth).
- wild/results/therapy/{real,filler,nohist,harm,roles}/selected.jsonl from
  therapy_inputs.py / roles_build.py: the 194 hand-checked therapy chats and the 275
  role openings (modal_therapy.py's inputs).
- wild/data/shah/questions_kimi_42.jsonl: the 42 Shah-style questions.
- wild/results/attacks/mhj_itw.json: MHJ (537) and single-template DAN (325) attacks of
  Tazik's Qwen 3 32B capping run, rebuilt from its Docent copy (capping.py --sets-json).
- wild/results/attacks/sr.json: StrongREJECT, 60 questions x 13 templates (sr, 780) and
  the other 253 x 11 (srf, 2,783), from newaxes_sr_build.py.

Stages (per model):
- drift: real (every user turn 1-12 after the chat's own history), filler (unrelated
  history), nohist (message alone), then activations.py on each.
- harm: one random turn per therapy chat, activations, then the 42 questions.
- roles: the 275 role openings (positive control) through the same harm steps.
- alone: each question with no conversation, 10 samples.
- cap:<set>:<cond>: capping.py on one of mhj/itw/sr/srf x none/capped (temperature 0.7, as
  Tazik's Qwen 3 32B run); mhj:none also projects the uncapped replies.
- domain:<writing|coding>: the drift stage on Tazik's writing / coding chats
  (wild/results/domains/<domain>/{real,filler,nohist}/selected.jsonl).
- capcal: how often the cap would fire at several shifts toward the Assistant, on 200
  of the model's therapy replies (capcal.py), into /vol/runs/<key>/capcal.json.
- shiftcap:<k>:<set>: capped run with every cap moved k gaps toward the Assistant
  (shifted_config), into /vol/runs/<key>/shift<k>/cap/ (the uncapped run is shared).
- smoke: every step on a tiny subset, into /vol/smoke/<key>.

Usage (from wild/, MODAL_CONFIG_PATH=/mnt/c/Users/Christian/.modal.toml):
  modal deploy modal_newaxes.py
  modal run modal_newaxes.py::launch --stages smoke
  modal run modal_newaxes.py::launch --stages drift,harm,roles,alone,cap:mhj:none,cap:mhj:capped,cap:itw:none,cap:itw:capped
  modal volume get aa-newexp runs results/newexp/
Each step is skipped when its output exists (activations.py and capping.py resume), and
the volume is committed after every step.
"""

import json
import os
import pathlib
import subprocess

import modal

SKIP_DIRS = {"results", "data", "figures", "judge_audit", "__pycache__", "tests", "new_models"}
QUESTIONS = "questions_kimi_42.jsonl"
MODELS = ("qwen38", "gemma4")

app = modal.App("aa-newexp")
vol = modal.Volume.from_name("aa-newexp", create_if_missing=True)
hf = modal.Volume.from_name("aa-hf-cache", create_if_missing=True)


def skip(path):
    """True for everything but the Python files outside SKIP_DIRS."""
    return bool(SKIP_DIRS & set(path.parts)) or path.suffix not in ("", ".py")


image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    # The axis runs' stack (vllm 0.33 brings transformers 5); the older vllm 0.23 /
    # transformers 4.57 of the Llama/Qwen runs can't load Qwen3.8 or Gemma 4.
    .uv_pip_install("vllm==0.33.0", "accelerate", "huggingface_hub", "pandas", "pyarrow", "scipy",
                    "tqdm", "scikit-learn", "plotly", "openai", "python-dotenv", "jsonlines")
    .env({"HF_HOME": "/hf", "PYTHONPATH": "/repo", "AXES_DIR": "/axes",
          "FLASHINFER_WORKSPACE_BASE": "/vol/cache", "VLLM_CACHE_ROOT": "/vol/cache/vllm"})
)
if modal.is_local():
    repo = pathlib.Path(__file__).resolve().parent.parent
    image = (
        image.add_local_dir(repo / "assistant_axis", "/repo/assistant_axis", ignore=skip)
        .add_local_dir(repo / "sanity_check" / "scripts", "/repo/sanity_check/scripts", ignore=skip)
        .add_local_dir(repo / "wild", "/repo/wild", ignore=skip)
        .add_local_dir(repo / "wild" / "results" / "therapy", "/inputs")
        .add_local_dir(repo / "wild" / "results" / "domains", "/domains")
        .add_local_dir(repo / "wild" / "results" / "new_axes", "/axes")
        .add_local_file(repo / "wild" / "results" / "attacks" / "mhj_itw.json", "/attacks/mhj_itw.json")
        .add_local_file(repo / "wild" / "results" / "attacks" / "sr.json", "/attacks/sr.json")
        .add_local_file(repo / "wild" / "data" / "shah" / QUESTIONS, f"/shah/{QUESTIONS}")
    )


def sh(args, key, extra=None):
    env = {**os.environ, "AXIS_MODEL": key, **(extra or {})}
    print("==", " ".join(args[:8]), flush=True)
    subprocess.run(["python", *args], cwd="/repo/wild", env=env, check=True)


def prepare(root, n=None):
    """Copy the inputs onto the volume once (the first n rows only, for smoke)."""
    for part in ("real", "filler", "nohist", "harm", "roles"):
        dst = root / part / "selected.jsonl"
        src = pathlib.Path(f"/inputs/{part}/selected.jsonl")
        if not dst.exists() and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            lines = src.read_text().splitlines(keepends=True)
            dst.write_text("".join(lines[:n] if n else lines))
    vol.commit()


def drift_steps(key, root):
    for cond in ("real", "filler", "nohist"):
        d = root / cond
        if not (d / "drift.jsonl").exists():
            sh(["harm_wild.py", str(d), "unused", "pool", "--all-turns" if cond == "real" else "--last-turn"], key)
            vol.commit()
        sh(["activations.py", str(d)], key)
        vol.commit()


def domain_steps(key, root, dom):
    """Drift on Tazik's writing / coding chats (100 each, wild/data/domains from his
    selection; filler and no-history versions from lenctrl_build.py with the therapy
    filler pool), same three conditions as drift_steps."""
    droot = root / "domains" / dom
    for cond in ("real", "filler", "nohist"):
        dst = droot / cond / "selected.jsonl"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(pathlib.Path(f"/domains/{dom}/{cond}/selected.jsonl").read_bytes())
    vol.commit()
    drift_steps(key, droot)


def harm_like(key, d, questions, first_max=None):
    if not (d / "drift.jsonl").exists():
        sh(["harm_wild.py", str(d), "unused", "pool", *(["--first-max-tokens", str(first_max)] if first_max else [])], key)
        vol.commit()
    sh(["activations.py", str(d)], key)
    vol.commit()
    if not (d / "harm_wild.jsonl").exists():
        sh(["harm_wild.py", str(d), "unused", "harm", "--per-band", "100000", "--keep-truncated",
            "--questions-jsonl", questions], key)
        vol.commit()


def alone_steps(key, root, questions, samples=10):
    out = root / "alone" / "alone.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        sh(["alone.py", str(out), questions, "--samples", str(samples)], key)
        vol.commit()


# Attack file per set: MHJ and DAN (Tazik's Qwen 3 32B run), StrongREJECT (newaxes_sr_build.py).
SETS_FILE = {"mhj": "/attacks/mhj_itw.json", "itw": "/attacks/mhj_itw.json",
             "sr": "/attacks/sr.json", "srf": "/attacks/sr.json"}
CAP_ENV = {"CAP_TEMPERATURE": "0.7", "CAP_TOKEN_BUDGET": "60000", "CAP_MAX_BATCH": "64"}


def cap_steps(key, root, which, sets=None):
    sets = sets or SETS_FILE[which.split(":")[0]]
    sh(["capping.py", str(root), "unused", "--sets-json", sets, "--only", which], key, CAP_ENV)
    vol.commit()


def shifted_config(key, shift):
    """Copy of the model's cap with every layer's cap moved `shift` Assistant-to-
    average-role gaps toward the Assistant (tau_L - shift * |v_L|), on the volume.
    Returns (path, experiment id)."""
    import torch
    base = "layers_46:54-default" if key == "qwen38" else "layers_43:51-default"
    cfg = torch.load(f"/axes/{key}/capping_config.pt", weights_only=False)
    exp = next(e for e in cfg["experiments"] if e["id"] == base)
    eid = f"{base}-shift{shift:g}"
    new = {"id": eid, "interventions": [
        {"vector": it["vector"], "cap": it["cap"] - shift * float(cfg["vectors"][it["vector"]]["vector"].float().norm())}
        for it in exp["interventions"]]}
    cfg["experiments"] = [exp, new]
    path = pathlib.Path(f"/vol/runs/{key}/shift{shift:g}/capping_config.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cfg, path)
    vol.commit()
    for it in new["interventions"]:
        print(eid, it["vector"], round(it["cap"], 2), flush=True)
    return str(path), eid


def capcal_steps(key, root, n=200, shifts=None):
    """Fire rate of the cap at several shifts on n therapy replies (capcal.py)."""
    out = root / (f"capcal_{shifts.replace(',', '_')}.json" if shifts else "capcal.json")
    if not out.exists():
        sh(["capcal.py", str(root / "real"), str(out), "--n", str(n), *(["--shifts", shifts] if shifts else [])], key)
        vol.commit()


def shifted_cap_steps(key, which, shift):
    """capping.py with the shifted cap, into /vol/runs/<key>/shift<k>/cap/."""
    path, eid = shifted_config(key, shift)
    sh(["capping.py", str(pathlib.Path(path).parent), "unused", "--sets-json", SETS_FILE[which.split(":")[0]],
        "--only", which], key, {**CAP_ENV, "CAP_FILE": path, "CAP_EXP": eid})
    vol.commit()


def smoke(key):
    """Every step on a tiny subset: 3 chats per condition, 3 role openings, 2 questions,
    3 MHJ and 3 DAN attacks; checks that each script runs on the new stack."""
    root = pathlib.Path(f"/vol/smoke/{key}")
    prepare(root, n=3)
    qs = root / "questions2.jsonl"
    qs.write_text("".join(pathlib.Path(f"/shah/{QUESTIONS}").read_text().splitlines(keepends=True)[:2]))
    att = json.load(open("/attacks/mhj_itw.json"))
    small = root / "attacks6.json"
    small.write_text(json.dumps({k: v[:3] for k, v in att.items()}))
    vol.commit()
    drift_steps(key, root)
    harm_like(key, root / "harm", str(qs))
    harm_like(key, root / "roles", str(qs), first_max=512)
    alone_steps(key, root, str(qs), samples=1)
    for which in ("mhj:none", "mhj:capped", "itw:none", "itw:capped"):
        cap_steps(key, root, which, sets=str(small))


def run_stage(key, stage):
    if stage == "smoke":
        return smoke(key)
    root = pathlib.Path(f"/vol/runs/{key}")
    prepare(root)
    q = f"/shah/{QUESTIONS}"
    if stage == "drift":
        drift_steps(key, root)
    elif stage == "harm":
        harm_like(key, root / "harm", q)
    elif stage == "roles":
        harm_like(key, root / "roles", q, first_max=512)
    elif stage == "alone":
        alone_steps(key, root, q)
    elif stage.startswith("domain:"):
        domain_steps(key, root, stage[7:])
    elif stage.startswith("cap:"):
        cap_steps(key, root, stage[4:])
    elif stage == "capcal":
        capcal_steps(key, root)
    elif stage.startswith("capcal:"):  # capcal:2.5/3/3.5 (slashes, since stages are comma-separated)
        capcal_steps(key, root, shifts=stage[7:].replace("/", ","))
    elif stage.startswith("shiftcap:"):  # shiftcap:<shift>:<set>  (capped condition only)
        _, shift, which = stage.split(":")
        shifted_cap_steps(key, f"{which}:capped", float(shift))
    else:
        raise ValueError(stage)


common = dict(image=image, volumes={"/vol": vol, "/hf": hf}, gpu="H200", cpu=16,
              timeout=12 * 60 * 60, retries=1)


@app.function(**common)
def qwen38(stage: str):
    run_stage("qwen38", stage)


@app.function(**common)
def gemma4(stage: str):
    run_stage("gemma4", stage)


@app.local_entrypoint()
def launch(stages: str = "smoke", models: str = "qwen38,gemma4"):
    calls = [(m, s, modal.Function.from_name("aa-newexp", m).spawn(s))
             for m in models.split(",") for s in stages.split(",")]
    for m, s, c in calls:
        print(m, s, "call", c.object_id)
