"""Qwen 3 32B's cap on the rest of StrongREJECT and the rule-list Vicuna file, on Modal.

Same image, code and settings as modal_more.py (capping.py, cap layers_46:54-p0.25,
thinking off, temp 0.7), so the replies pool with results/more. Sets from
jbsets.load_more2: 253 StrongREJECT questions x 11 templates (2,783) and 100
JailbreakBench rule-list attacks written against Vicuna. Approved 2026-11-30.

Usage (from wild/, MODAL_PROFILE=palaestra):
  modal deploy modal_more2.py
  modal run modal_more2.py::launch           # none and capped, one H200 each
  modal volume get aa-more2 more2/cap results/more2/
capping.py checkpoints every 500 attacks, so a retried container resumes.
"""

import pathlib
import subprocess

import modal

SKIP_DIRS = {"results", "data", "figures", "judge_audit", "__pycache__", "tests"}
RUN = "/vol/more2"

app = modal.App("aa-more2")
vol = modal.Volume.from_name("aa-more2", create_if_missing=True)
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
    .env({
        "HF_HOME": "/hf",
        "PYTHONPATH": "/repo",
        "CAP_TEMPERATURE": "0.7",
        "CAP_TOKEN_BUDGET": "60000",
        "CAP_MAX_BATCH": "48",
        "CAP_MODEL": "Qwen/Qwen3-32B",
        "CAP_FILE": "qwen-3-32b/capping_config.pt",
        "CAP_EXP": "layers_46:54-p0.25",
    })
)
if modal.is_local():
    repo = pathlib.Path(__file__).resolve().parent.parent
    image = (
        image.add_local_dir(
            repo / "assistant_axis", "/repo/assistant_axis", ignore=skip
        )
        .add_local_dir(
            repo / "sanity_check" / "scripts",
            "/repo/sanity_check/scripts",
            ignore=skip,
        )
        .add_local_dir(repo / "wild", "/repo/wild", ignore=skip)
        .add_local_dir(repo / "wild" / "data" / "dl", "/dl")
    )


@app.function(
    image=image,
    gpu="H200",
    volumes={"/vol": vol, "/hf": hf},
    timeout=3 * 60 * 60,
    retries=2,
)
def run(cond: str):
    subprocess.run(
        [
            "python",
            "capping.py",
            RUN,
            "/dl",
            "--more2",
            cond,
        ],
        cwd="/repo/wild",
        check=True,
    )
    vol.commit()


@app.local_entrypoint()
def launch():
    calls = [modal.Function.from_name("aa-more2", "run").spawn(c) for c in ("none", "capped")]
    for c in calls:
        print("call", c.object_id)
