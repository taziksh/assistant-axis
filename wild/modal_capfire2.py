"""How much Qwen 3 32B's released cap binds on the added jailbreak sets, on Modal.

modal_capfire.py's measurement (capfire.py: no generation, no judging) on the
uncapped replies of the sets added after it, all capping.py runs with the same
settings: sr and jbb (results/more/cap), srf and jbbx (results/more2/cap), wjb
(results/wjb/cap); 6,096 replies. Same app and volume, new folder jbfire2.

Usage (from wild/, MODAL_PROFILE=palaestra):
  modal deploy modal_capfire2.py
  modal run modal_capfire2.py::launch
  modal volume get aa-capfire jbfire2 results/capfire/qwen/
capfire.py appends one row per attack and the volume is committed after each
set, so a retried container resumes.
"""

import pathlib
import subprocess

import modal

SKIP_DIRS = {"results", "data", "figures", "judge_audit", "__pycache__", "tests"}
OUT = "/vol/jbfire2"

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
        .add_local_file(wild / "results/more/cap/sr_none.jsonl", "/inputs/sr_none.jsonl")
        .add_local_file(wild / "results/more/cap/jbb_none.jsonl", "/inputs/jbb_none.jsonl")
        .add_local_file(wild / "results/more2/cap/srf_none.jsonl", "/inputs/srf_none.jsonl")
        .add_local_file(wild / "results/more2/cap/jbbx_none.jsonl", "/inputs/jbbx_none.jsonl")
        .add_local_file(wild / "results/wjb/cap/wjb_none.jsonl", "/inputs/wjb_none.jsonl")
    )


@app.function(
    image=image,
    gpu="H200",
    volumes={"/vol": vol, "/hf": hf},
    timeout=2 * 60 * 60,
    retries=1,
)
def run2():
    import os

    os.makedirs(OUT, exist_ok=True)
    jobs = [
        ["sets", "/dl", s, f"/inputs/{s}_none.jsonl", f"{OUT}/{s}.jsonl"]
        for s in ("jbb", "jbbx", "sr", "srf", "wjb")
    ]
    for job in jobs:
        subprocess.run(["python", "capfire.py", *job], cwd="/repo/wild", check=True)
        vol.commit()


@app.local_entrypoint()
def launch():
    call = modal.Function.from_name("aa-capfire", "run2").spawn()
    print("call", call.object_id)
