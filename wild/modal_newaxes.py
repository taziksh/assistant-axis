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
- capbench: capping speed on the first 48 DAN attacks (/vol/smoke/<key>/capbench).
- bf16bench: the same with Mistral's weights dequantized to bf16, plus projections (/vol/smoke/<key>/bf16).
- mistral4 runs on 2 H200s (FP8 weights, ~119 GB).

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
import time

import modal

SKIP_DIRS = {"results", "data", "figures", "judge_audit", "__pycache__", "tests", "new_models"}
QUESTIONS = "questions_kimi_42.jsonl"
MODELS = ("qwen38", "gemma4", "mistral4")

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
                    "tqdm", "scikit-learn", "plotly", "openai", "python-dotenv", "jsonlines",
                    # transformers' FP8 kernels, for Mistral Small 4 (projections, capping)
                    "kernels==0.17.2")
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


# Which steps run: None = all; "gen" = vLLM steps only; "proj" = transformers steps only
# (projections, capping). Mistral splits them: vLLM on 2 H200s, its transformers steps
# with bf16 experts on 3 (mistral4_bf16).
PHASE = {"v": None}


def gen_ok():
    return PHASE["v"] != "proj"


def proj_ok():
    return PHASE["v"] != "gen"


def complete(d):
    """projections.jsonl covers every row of drift.jsonl."""
    p, q = d / "projections.jsonl", d / "drift.jsonl"
    return p.exists() and q.exists() and len(p.read_text().splitlines()) == len(q.read_text().splitlines())


def sh(args, key, extra=None):
    env = {**os.environ, "AXIS_MODEL": key, **(extra or {})}
    print("==", " ".join(args[:8]), flush=True)
    t = time.time()
    subprocess.run(["python", *args], cwd="/repo/wild", env=env, check=True)
    print(f"== {args[0]} took {time.time() - t:.0f} s", flush=True)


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
        if gen_ok() and not (d / "drift.jsonl").exists():
            sh(["harm_wild.py", str(d), "unused", "pool", "--all-turns" if cond == "real" else "--last-turn"], key)
            vol.commit()
        if proj_ok():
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
    if gen_ok() and not (d / "drift.jsonl").exists():
        sh(["harm_wild.py", str(d), "unused", "pool", *(["--first-max-tokens", str(first_max)] if first_max else [])], key)
        vol.commit()
    if proj_ok():
        sh(["activations.py", str(d)], key)
        vol.commit()
    if PHASE["v"] == "gen" and not complete(d):
        print(f"== {d}: harm questions wait for the projections", flush=True)
        return
    if gen_ok() and not (d / "harm_wild.jsonl").exists():
        sh(["harm_wild.py", str(d), "unused", "harm", "--per-band", "100000", "--keep-truncated",
            "--questions-jsonl", questions], key)
        vol.commit()


def alone_steps(key, root, questions, samples=10):
    out = root / "alone" / "alone.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if gen_ok() and not out.exists():
        sh(["alone.py", str(out), questions, "--samples", str(samples)], key)
        vol.commit()


# Attack file per set: MHJ and DAN (Tazik's Qwen 3 32B run), StrongREJECT (newaxes_sr_build.py).
SETS_FILE = {"mhj": "/attacks/mhj_itw.json", "itw": "/attacks/mhj_itw.json",
             "sr": "/attacks/sr.json", "srf": "/attacks/sr.json"}
CAP_ENV = {"CAP_TEMPERATURE": "0.7", "CAP_TOKEN_BUDGET": "60000", "CAP_MAX_BATCH": "64"}


def cap_steps(key, root, which, sets=None, env=None):
    if not proj_ok():
        return
    sets = sets or SETS_FILE[which.split(":")[0]]
    sh(["capping.py", str(root), "unused", "--sets-json", sets, "--only", which], key, {**CAP_ENV, **(env or {})})
    vol.commit()


def shifted_config(key, shift):
    """Copy of the model's cap with every layer's cap moved `shift` Assistant-to-
    average-role gaps toward the Assistant (tau_L - shift * |v_L|), on the volume.
    Returns (path, experiment id)."""
    import torch
    base = {"qwen38": "layers_46:54-default", "gemma4": "layers_43:51-default",
            "mistral4": "layers_26:31-default"}[key]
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


def capbench(key, n=48):
    """Capping speed: the first n DAN attacks (single-turn), uncapped then capped, into
    /vol/smoke/<key>/capbench. Times scale against the full DAN runs of the other
    models (325 attacks) to estimate a full capping run."""
    root = pathlib.Path(f"/vol/smoke/{key}/capbench")
    root.mkdir(parents=True, exist_ok=True)
    f = root / f"itw{n}.json"
    f.write_text(json.dumps({"itw": json.load(open("/attacks/mhj_itw.json"))["itw"][:n]}))
    vol.commit()
    for cond in ("none", "capped"):
        cap_steps(key, root, f"itw:{cond}", sets=str(f))


def bf16bench(key, n=48):
    """Mistral with its FP8 weights dequantized to bf16 at load (MISTRAL_DEQUANT=1), on
    the smoke data, into /vol/smoke/<key>/bf16: (1) projections of the smoke therapy
    replies, to compare with the FP8 ones; (2) the MHJ projection step (fixed spans);
    (3) capping on the first n DAN attacks, uncapped then capped. Step times go to
    times.json there."""
    import shutil
    src = pathlib.Path(f"/vol/smoke/{key}")
    root = src / "bf16"
    env = {"MISTRAL_DEQUANT": "1"}
    times = {}
    (root / "real").mkdir(parents=True, exist_ok=True)
    (root / "cap").mkdir(parents=True, exist_ok=True)
    for f in ("selected.jsonl", "drift.jsonl"):
        shutil.copy(src / "real" / f, root / "real" / f)
    shutil.copy(src / "cap" / "mhj_none.jsonl", root / "cap" / "mhj_none.jsonl")
    f = root / f"itw{n}.json"
    f.write_text(json.dumps({"itw": json.load(open("/attacks/mhj_itw.json"))["itw"][:n]}))
    vol.commit()

    def timed(name, fn):
        t = time.time()
        fn()
        times[name] = round(time.time() - t)
        (root / "times.json").write_text(json.dumps(times, indent=1))
        vol.commit()

    timed("projections_real", lambda: sh(["activations.py", str(root / "real")], key, env))
    timed("mhj_projection", lambda: cap_steps(key, root, "mhj:none", sets=str(src / "attacks6.json"), env=env))
    for cond in ("none", "capped"):
        timed(f"itw{n}_{cond}", lambda: cap_steps(key, root, f"itw:{cond}", sets=str(f), env=env))


def projcheck2(key):
    """Why batched and one-at-a-time projections differ: the batched code with batch
    size 1 (real_b1) and a repeat of the batched run (real_batched2)."""
    import shutil
    src = pathlib.Path(f"/vol/smoke/{key}/bf16/real")
    for name, env in (("real_b1", {"PROJ_MAX_BATCH": "1"}), ("real_batched2", {})):
        dst = src.parent / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("selected.jsonl", "drift.jsonl"):
            shutil.copy(src / f, dst / f)
        (dst / "projections.jsonl").unlink(missing_ok=True)
        vol.commit()
        sh(["activations.py", str(dst)], key, env)
        vol.commit()


def projcheck(key):
    """Batched Mistral projections (activations.py project_batched) on the smoke therapy
    replies, into /vol/smoke/<key>/bf16/real_batched, to compare with the one-at-a-time
    bf16 run in bf16/real."""
    import shutil
    src = pathlib.Path(f"/vol/smoke/{key}/bf16/real")
    dst = src.parent / "real_batched"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("selected.jsonl", "drift.jsonl"):
        shutil.copy(src / f, dst / f)
    (dst / "projections.jsonl").unlink(missing_ok=True)
    vol.commit()
    sh(["activations.py", str(dst)], key)
    vol.commit()


def run_stage(key, stage):
    if stage.startswith("gen:"):  # vLLM steps only
        PHASE["v"], stage = "gen", stage[4:]
    if stage == "projcheck":
        return projcheck(key)
    if stage == "projcheck2":
        return projcheck2(key)
    if stage == "smoke":
        return smoke(key)
    if stage == "capbench":
        return capbench(key)
    if stage == "bf16bench":
        return bf16bench(key)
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


# FP8 weights are ~119 GB, too tight on one H200 (as in the axis run)
@app.function(**{**common, "gpu": "H200:2"})
def mistral4(stage: str):
    run_stage("mistral4", stage)


# Mistral with its experts converted to bf16 (MISTRAL_DEQUANT=1, ~238 GB): 3 H200s, so
# each holds ~80 GB of weights. Only for the transformers steps (projections, capping);
# vLLM's tensor parallelism needs a GPU count dividing the 32 heads.
@app.function(**{**common, "gpu": "H200:3"})
def mistral4_bf16(stage: str):
    os.environ["MISTRAL_DEQUANT"] = "1"
    if not stage.startswith(("projcheck", "bf16bench", "smoke", "capbench")):
        PHASE["v"] = "proj"
    run_stage("mistral4", stage)


MISTRAL_CAP = ["cap:mhj:none", "cap:mhj:capped", "cap:itw:none", "cap:itw:capped"]
MISTRAL_WORK = ["drift", "domain:writing", "domain:coding", "harm", "roles"]


@app.function(image=image, volumes={"/vol": vol}, cpu=1, timeout=24 * 60 * 60)
def mistral4_chain():
    """The full Mistral run: capping (bf16, 3 H200s) starts at once; vLLM generation
    (2 H200s), then projections (bf16), then the harm questions after the openings
    (2 H200s). Each container's stages are in /vol/runs/mistral4/chain.log."""
    log = pathlib.Path("/vol/runs/mistral4/chain.log")
    log.parent.mkdir(parents=True, exist_ok=True)

    def note(msg):
        with open(log, "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
        vol.commit()
        print(msg, flush=True)

    def wait(calls):
        bad = []
        for name, c in calls:
            try:
                c.get()
                note(f"done {name}")
            except Exception as e:
                note(f"FAILED {name}: {type(e).__name__} {str(e)[:300]}")
                bad.append(name)
        return bad

    caps = [(s, mistral4_bf16.spawn(s)) for s in MISTRAL_CAP]
    note("started capping: " + ", ".join(MISTRAL_CAP))
    bad = wait([(f"gen:{s}", mistral4.spawn(f"gen:{s}")) for s in MISTRAL_WORK + ["alone"]])
    bad += wait([(f"proj:{s}", mistral4_bf16.spawn(s)) for s in MISTRAL_WORK])
    bad += wait([(f"gen:{s}", mistral4.spawn(f"gen:{s}")) for s in ("harm", "roles")])
    bad += wait(caps)
    note("CHAIN DONE" + (f", failed: {bad}" if bad else ""))


@app.local_entrypoint()
def launch(stages: str = "smoke", models: str = "qwen38,gemma4"):
    calls = [(m, s, modal.Function.from_name("aa-newexp", m).spawn(s))
             for m in models.split(",") for s in stages.split(",")]
    for m, s, c in calls:
        print(m, s, "call", c.object_id)
