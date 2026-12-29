# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""One-off setup: model repo (safetensors + tokenizer + configs) and the
Docker Space (source upload + HF_TOKEN secret).

Run inside the avx2 container (has huggingface_hub + the HF_TOKEN env):
    docker compose -f docker/docker-compose.yml run --rm -e HF_TOKEN avx2 \
        python /repo/scripts/setup_hf_space.py
"""

import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

MODEL_REPO = "pranavupadhyaya52/gemma-3.2-1b-nanoquant"
SPACE_REPO = "pranavupadhyaya52/nanoquant-gemma-cpu"
BASE_MODEL_ID = "google/gemma-3-1b-it"
SF_FILENAME = "gemma-3-1b-it-nanoquant.safetensors"


def main():
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    assert api.token, "HF_TOKEN must be set in the environment"

    # ---------------------------------------------------------------
    # 1. Model repo: safetensors + tokenizer + configs
    # ---------------------------------------------------------------
    api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True, private=True)
    print(f"[model] repo ready: {MODEL_REPO}")

    existing = {s.rfilename for s in api.model_info(MODEL_REPO).siblings}
    operations = []

    sf_local = Path("/repo/checkpoints") / SF_FILENAME
    if not sf_local.exists():
        raise FileNotFoundError(f"{sf_local} missing — mount the checkpoints")
    if SF_FILENAME not in existing:
        operations.append(CommitOperationAdd(path_in_repo= SF_FILENAME,
                           path_or_fileobj= str(sf_local)))

    # tokenizer + base configs from the gated Gemma repo
    for fname in ("tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "tokenizer.model"):
        try:
            local = hf_hub_download(BASE_MODEL_ID, fname)
            if fname not in existing:
                operations.append(CommitOperationAdd(path_in_repo= fname,
                                   path_or_fileobj= local))
        except Exception as e:
            print(f"[model] tokenizer file {fname}: skipped ({e})")

    # quantization + base model configs (so from_pretrained works)
    quant_config = {
        "model_id": BASE_MODEL_ID,
        "bits": 1.0, "seed": 0, "num_calib_samples": 2048,
        "calib_dataset": "razorcal (Nickyang/RazorCal, chat-template rendered)",
        "calib_strategy": "online", "calib_shrinkage": 0.4, "seqlen": 2048,
        "admm_type": "nanoquant", "tune_epochs": "smoke (1 epoch each)",
    }
    operations.append(CommitOperationAdd(path_in_repo= "nanoquant_config.json",
                       path_or_fileobj= json.dumps(quant_config, indent=2).encode()))
    operations.append(CommitOperationAdd(path_in_repo= "base_model.json",
                       path_or_fileobj= json.dumps(
                           {"model_id": BASE_MODEL_ID}, indent=2).encode()))

    if operations:
        api.create_commit(repo_id=MODEL_REPO, repo_type="model",
                          operations=operations,
                          commit_message="NanoQuant 1-bit checkpoint "
                                         "(RazorCal 2048, smoke tuning)")
        print(f"[model] uploaded {len(operations)} files")
    else:
        print("[model] nothing to upload")

    # ---------------------------------------------------------------
    # 2. Docker Space: source upload
    # ---------------------------------------------------------------
    api.create_repo(SPACE_REPO, repo_type="space", exist_ok=True,
                    private=True, space_sdk="docker", space_hardware="cpu-basic")
    print(f"[space] repo ready: {SPACE_REPO}")

    space_dir = _REPO / "docker" / "hf_space"
    operations = [
        CommitOperationAdd(path_in_repo="Dockerfile",
                           path_or_fileobj=str(space_dir / "Dockerfile")),
        CommitOperationAdd(path_in_repo="app.py",
                           path_or_fileobj=str(space_dir / "app.py")),
        CommitOperationAdd(path_in_repo="README.md",
                           path_or_fileobj=str(space_dir / "README.md")),
    ]
    # NanoQuant sources the Space builds against (extension + loader)
    for f in Path(_REPO / "src").rglob("*"):
        if f.is_file() and f.suffix in (".py", ".cpp", ".h", ".cuh", ".cu"):
            rel = f.relative_to(_REPO / "src")
            if "cuda" in str(rel):
                continue  # the Space builds CPU-only; skip CUDA sources
            operations.append(CommitOperationAdd(path_in_repo= f"src/{rel.as_posix()}",
                               path_or_fileobj= str(f)))
    api.create_commit(repo_id=SPACE_REPO, repo_type="space",
                      operations=operations,
                      commit_message="NanoQuant AVX2 CPU chat (Streamlit)")
    print(f"[space] uploaded {len(operations)} files")

    # ---------------------------------------------------------------
    # 3. HF_TOKEN secret for the gated tokenizer
    # ---------------------------------------------------------------
    try:
        api.add_space_secret(SPACE_REPO, "HF_TOKEN", os.environ["HF_TOKEN"])
        print("[space] HF_TOKEN secret set")
    except Exception as e:
        print(f"[space] secret setup failed ({e}) — add it manually in "
              f"Space settings")

    print(f"\n[done] Space build: https://huggingface.co/spaces/{SPACE_REPO}")


if __name__ == "__main__":
    main()
