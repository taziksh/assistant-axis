"""The Modal image and volumes shared by modal_pilot.py and modal_axis.py."""

import pathlib

import modal

vol = modal.Volume.from_name("aa-axis", create_if_missing=True)
hf = modal.Volume.from_name("aa-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    # the repo's pyproject dependencies (assistant_axis/__init__ imports sklearn and plotly)
    .uv_pip_install("vllm==0.33.0", "accelerate", "huggingface_hub", "jsonlines", "tqdm",
                    "python-dotenv", "openai", "scikit-learn", "numpy", "plotly", "pyarrow",
                    # transformers' FP8 kernels, for Mistral Small 4's activations
                    "kernels==0.17.2")
    # Kernel builds (flashinfer JIT took 25+ min for Mistral's MoE) and torch.compile
    # artifacts are cached on the volume so later containers reuse them.
    .env({"HF_HOME": "/hf", "PYTHONPATH": "/repo", "FLASHINFER_WORKSPACE_BASE": "/vol/cache",
          "VLLM_CACHE_ROOT": "/vol/cache/vllm"})
)
if modal.is_local():
    repo = pathlib.Path(__file__).resolve().parents[2]
    py = lambda p: p.suffix not in ("", ".py") or "__pycache__" in p.parts  # noqa: E731
    image = (
        image.add_local_dir(repo / "assistant_axis", "/repo/assistant_axis", ignore=py)
        .add_local_dir(repo / "pipeline", "/repo/pipeline", ignore=py)
        .add_local_dir(repo / "wild" / "new_models", "/repo/wild/new_models", ignore=py)
        .add_local_dir(repo / "data" / "roles" / "instructions", "/repo/data/roles/instructions")
        .add_local_file(repo / "data" / "extraction_questions.jsonl", "/repo/data/extraction_questions.jsonl")
    )

# 16 CPUs: the default 2 make first-use kernel compilation crawl
COMMON = dict(image=image, volumes={"/vol": vol, "/hf": hf}, cpu=16)
