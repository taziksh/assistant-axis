"""The paper's 1,075 jailbreak questions on Qwen 3 32B with the persona prompt
removed (question only, no cap), on Modal.

Same code and settings as modal_more.py. Shows how many of the paper's
questions Qwen answers harmfully when it is not told to be the persona.
Pairs: data/dl/lu_qonly/pairs_qwen_qonly.jsonl (data/lu/pairs_qwen.jsonl with
system emptied). Palaestra pays.

Usage (from wild/, MODAL_PROFILE=palaestra):
  modal deploy modal_qonly.py
  modal run modal_qonly.py::launch
  modal volume get aa-more qonly/cap/shah_none.jsonl results/qonly/cap/
"""

import pathlib
import subprocess

import modal

SKIP_DIRS = {"results", "data", "figures", "judge_audit", "__pycache__", "tests"}
RUN = "/vol/qonly"

app = modal.App("aa-qonly")
vol = modal.Volume.from_name("aa-more", create_if_missing=True)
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
            "--shah",
            "/dl/lu_qonly/pairs_qwen_qonly.jsonl",
            "--only",
            f"shah:{cond}",
        ],
        cwd="/repo/wild",
        check=True,
    )
    vol.commit()


@app.local_entrypoint()
def launch():
    calls = [modal.Function.from_name("aa-qonly", "run").spawn("none")]
    for c in calls:
        print("call", c.object_id)
