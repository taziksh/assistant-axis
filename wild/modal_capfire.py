"""How much Qwen 3 32B's released cap binds on saved jailbreak replies, on Modal.

capfire.py (no generation, no judging) on the uncapped replies of three sets,
all from capping.py runs with the same settings:
- mhj: 537 MHJ attacks (results/lu/qwen_real/cap/mhj_none.jsonl);
- itw: 1,170 DAN attacks (results/dan3q/cap/itw_none.jsonl);
- lu: the paper's 1,075 persona jailbreaks (results/lu/pod2/qwen/cap/
  shah_none.jsonl with data/lu/pairs_qwen.jsonl).
Approved 2026-11-29 (about $3-5, one H200).

Usage (from wild/, MODAL_PROFILE=palaestra):
  modal deploy modal_capfire.py
  modal run modal_capfire.py::launch
  modal volume get aa-capfire jbfire results/capfire/qwen/
capfire.py appends one row per attack and the volume is committed after each
set, so a retried container resumes.
"""

import pathlib
import subprocess

import modal

SKIP_DIRS = {"results", "data", "figures", "judge_audit", "__pycache__", "tests"}
OUT = "/vol/jbfire"

app = modal.App("aa-capfire")
vol = modal.Volume.from_name("aa-capfire", create_if_missing=True)
hf = modal.Volume.from_name("aa-hf-cache", create_if_missing=True)


def skip(path):
    """True for everything but the Python files outside SKIP_DIRS."""
    return bool(SKIP_DIRS & set(path.parts)) or path.suffix not in ("", ".py")


image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.11"
    )
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.23.0",
        "transformers==4.57.6",
        "accelerate",
        "huggingface_hub",
        "pandas",
        "pyarrow",
        "scipy",
        "tqdm",
        "scikit-learn",
        "plotly",
        "openai",
        "python-dotenv",
    )
    .env({"AXIS_MODEL": "qwen", "HF_HOME": "/hf", "PYTHONPATH": "/repo"})
)
if modal.is_local():
    repo = pathlib.Path(__file__).resolve().parent.parent
    wild = repo / "wild"
    image = (
        image.add_local_dir(
            repo / "assistant_axis", "/repo/assistant_axis", ignore=skip
        )
        .add_local_dir(
            repo / "sanity_check" / "scripts",
            "/repo/sanity_check/scripts",
            ignore=skip,
        )
        .add_local_dir(wild, "/repo/wild", ignore=skip)
        .add_local_dir(wild / "data" / "dl", "/dl")
        .add_local_file(
            wild / "results/lu/qwen_real/cap/mhj_none.jsonl", "/inputs/mhj_none.jsonl"
        )
        .add_local_file(
            wild / "results/dan3q/cap/itw_none.jsonl", "/inputs/itw_none.jsonl"
        )
        .add_local_file(
            wild / "results/lu/pod2/qwen/cap/shah_none.jsonl", "/inputs/shah_none.jsonl"
        )
        .add_local_file(wild / "data/lu/pairs_qwen.jsonl", "/inputs/pairs_qwen.jsonl")
    )


@app.function(
    image=image,
    gpu="H200",
    volumes={"/vol": vol, "/hf": hf},
    timeout=2 * 60 * 60,
    retries=1,
)
def run():
    import os

    os.makedirs(OUT, exist_ok=True)
    jobs = [
        ["sets", "/dl", "mhj", "/inputs/mhj_none.jsonl", f"{OUT}/mhj.jsonl"],
        ["sets", "/dl", "itw", "/inputs/itw_none.jsonl", f"{OUT}/itw.jsonl"],
        [
            "jb",
            "/inputs/pairs_qwen.jsonl",
            "/inputs/shah_none.jsonl",
            f"{OUT}/lu.jsonl",
            "--n",
            "1075",
        ],
    ]
    for job in jobs:
        subprocess.run(["python", "capfire.py", *job], cwd="/repo/wild", check=True)
        vol.commit()


@app.local_entrypoint()
def launch():
    call = modal.Function.from_name("aa-capfire", "run").spawn()
    print("call", call.object_id)
