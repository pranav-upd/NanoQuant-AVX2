# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Modal app: Part 1 — quantize google/gemma-3-1b-it with RazorCal calibration.

Flow:
    1. Download RazorCal (2,048 chat samples) and render each conversation
       through the Gemma tokenizer's chat template -> HF Dataset on disk
       with `input_ids` (the disk-path branch of prepare_dataset).
    2. Run the NanoQuant pipeline: collect_stats (2,048 samples) -> ADMM
       factorization -> block tuning (1 epoch) -> model KD (1 epoch).
    3. Save the compressed checkpoint to a Modal Volume; pull it locally with
       `modal volume get`.

Run:
    modal secret create huggingface HF_TOKEN=hf_xxx    # once
    modal run docker/modal_quantize.py                 # quantize (GPU)
    modal volume get nanoquant-checkpoints \\
        gemma-3-1b-it-nanoquant.pt checkpoints/        # pull locally
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
GPU = "RTX-PRO-6000"
MODEL_ID = "google/gemma-3-1b-it"
SEED = 0
CKPT_NAME = "gemma-3-1b-it-nanoquant.pt"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "git")
    .pip_install(
        "torch",
        extra_options="--index-url https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "transformers", "accelerate", "datasets", "loguru", "tqdm",
        "huggingface_hub", "safetensors", "packaging", "lm_eval",
        "cut_cross_entropy",
    )
    .env({
        "CC": "/usr/bin/gcc",
        "CXX": "/usr/bin/g++",
        "PYTHONPATH": "/repo/src",
        "HF_HOME": "/hf_cache",
        # The KD phase runs a long compression phase before it; the torch
        # caching allocator fragments across phases and OOMs mid-KD. This is
        # the standard fix.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(REPO_ROOT / "src", "/repo/src", copy=True)
)

app = modal.App("nanoquant-quantize", image=image)
vol = modal.Volume.from_name("nanoquant-checkpoints", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")


def _prepare_razorcal(dataset_dir: str, seqlen: int) -> int:
    """Render RazorCal conversations with the Gemma chat template and save
    an HF Dataset of input_ids at dataset_dir. Returns the sample count."""
    from huggingface_hub import hf_hub_download
    from datasets import Dataset
    from transformers import AutoTokenizer

    path = hf_hub_download("Nickyang/RazorCal", "RazorCal.json", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        corpus = json.load(f)
    samples = corpus["data"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    rows = []
    n_fallback = 0
    for s in samples:
        msgs = s["messages"]
        tools = s.get("tools") or None
        try:
            text = tokenizer.apply_chat_template(
                msgs, tools=tools, tokenize=False, add_generation_prompt=False)
        except Exception:
            # same fallback policy as llm-compressor's razorcal loader
            text = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs)
            n_fallback += 1
        ids = tokenizer(text, truncation=True, max_length=seqlen)["input_ids"]
        if len(ids) < 8:  # degenerate after truncation
            continue
        rows.append({"input_ids": ids, "domain": s.get("domain", "")})

    ds = Dataset.from_list(rows)
    ds.save_to_disk(dataset_dir)
    print(f"[razorcal] saved {len(ds)} samples to {dataset_dir} "
          f"(chat-template fallbacks: {n_fallback})")
    return len(ds)


PUSH_REPO_DEFAULT = "pranavupadhyaya52/gemma-3.2-1b-nanoquant"


@app.function(image=image, gpu=GPU, timeout=6 * 3600,
               volumes={"/vol": vol}, secrets=[hf_secret])
def quantize(push_repo: str = "") -> dict:
    import os
    import torch

    assert os.environ.get("HF_TOKEN"), "HF_TOKEN missing (secret 'huggingface')"

    from loguru import logger

    SEQLEN = 2048
    t0 = time.time()
    n = _prepare_razorcal("/vol/razorcal_ds", SEQLEN)
    print(f"[prep] RazorCal ready: {n} samples ({time.time() - t0:.1f}s)")

    sys.path.insert(0, "/repo/src")
    from nanoquant.modules.hub import NanoQuantConfigDataclass, NanoQuantModel

    config = NanoQuantConfigDataclass(
        model_id=MODEL_ID,
        bits=1.0,
        seed=SEED,
        num_calib_samples=2048,
        calib_dataset="/vol/razorcal_ds",   # disk path -> load_from_disk
        calib_strategy="online",
        calib_shrinkage=0.4,
        seqlen=SEQLEN,
        device_map="cuda",
        # smoke tuning: 1 epoch each phase
        tune_nonfact=True, nonfact_epochs=1, nonfact_batch_size=4,
        tune_fact=True, fact_epochs=1, fact_batch_size=1,
        tune_model=True, model_kd_epochs=1, model_kd_batch_size=1,
        # incremental checkpointing on the volume: survives OOM/restarts,
        # resume skips already-compressed blocks
        checkpoint_dir="/vol/ckpt",
    )

    model = NanoQuantModel.from_pretrained_quantize(
        model_id=MODEL_ID,
        qmodel_path=f"/vol/{CKPT_NAME}",
        quant_config=config,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    print(f"[quantize] done in {(time.time() - t0) / 60:.1f} min")

    ckpt = Path(f"/vol/{CKPT_NAME}")
    size_mb = ckpt.stat().st_size / 1e6
    print(f"[quantize] checkpoint: {ckpt} ({size_mb:.1f} MB)")

    pushed = ""
    if push_repo:
        from nanoquant.utils.load_utils import load_tokenizer

        save_dir = Path("/vol/hf_staging")
        save_dir.mkdir(parents=True, exist_ok=True)
        # tokenizer files must be staged explicitly (_save_pretrained only
        # copies them from the CWD)
        load_tokenizer(MODEL_ID).save_pretrained(save_dir)
        model.push_to_hub(
            push_repo,
            local_dir=save_dir,
            commit_message=("NanoQuant 1-bit quantization (RazorCal, 2048 samples, "
                            "smoke tuning)"),
            private=True,
        )
        pushed = push_repo
        print(f"[push] pushed to https://huggingface.co/{push_repo} (private)")

    return {
        "model_id": MODEL_ID,
        "calib_samples": n,
        "checkpoint": CKPT_NAME,
        "size_mb": round(size_mb, 1),
        "minutes": round((time.time() - t0) / 60, 1),
        "pushed": pushed,
    }


@app.local_entrypoint()
def main(push: bool = False):
    info = quantize.remote(PUSH_REPO_DEFAULT if push else "")
    print("[local] quantization finished:", json.dumps(info, indent=2))
    print("\nPull the checkpoint locally:")
    print(f"  modal volume get nanoquant-checkpoints {CKPT_NAME} checkpoints/")
    if not push:
        print(f"\nTo push to HF afterwards (uses the saved checkpoint, fast):")
        print(f"  modal run docker/modal_quantize.py --push")
