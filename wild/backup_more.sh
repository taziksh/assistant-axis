#!/usr/bin/env bash
# Adds every local results folder that is missing from the private results backup
# (Hugging Face dataset taziksh/assistant-axis-wild-results, under results/), one commit per folder,
# then checks file sizes. Runs on dev in tmux; a rerun skips folders already there. Log: results/backup_more.log
cd "$(dirname "$0")"
set -a; . ../.env; set +a
exec >> results/backup_more.log 2>&1
echo "== $(date +%FT%T%z) start"
HF_HUB_DISABLE_PROGRESS_BARS=1 ../.venv/bin/python - <<"PY"
import os, time
from huggingface_hub import HfApi
api = HfApi(); REPO = "taziksh/assistant-axis-wild-results"
SKIP = (".ckpt", ".tmp")
def remote_sizes():
    return {f.path: f.size for f in api.list_repo_tree(REPO, repo_type="dataset", recursive=True) if hasattr(f, "size")}
def local_files(run):
    return [os.path.join(r, f) for r, _, fs in os.walk(f"results/{run}") for f in fs if not f.endswith(SKIP)]
remote = remote_sizes()
runs = sorted(d for d in os.listdir("results") if os.path.isdir(f"results/{d}")) + ["capfire/qwen/jbfire"]
todo = [r for r in runs if any(remote.get(p) != os.path.getsize(p) for p in local_files(r))]
print("folders to upload:", todo, flush=True)
for run in todo:
    for attempt in range(8):
        try:
            api.upload_folder(folder_path=f"results/{run}", path_in_repo=f"results/{run}", repo_id=REPO, repo_type="dataset",
                              commit_message=f"Add {run}", ignore_patterns=["*.ckpt", "*.tmp"])
            print(run, "uploaded", flush=True); break
        except Exception as e:
            print(run, "attempt", attempt + 1, "failed:", repr(e)[:300], flush=True); time.sleep(60)
remote = remote_sizes()
bad = [p for r in runs for p in local_files(r) if remote.get(p) != os.path.getsize(p)]
print("files still missing or different:", len(bad), bad[:20], "| private:", api.dataset_info(REPO).private, flush=True)
PY
echo "== $(date +%FT%T%z) backup done"
