# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Part 2: run a NanoQuant-compressed model on CPU with the AVX2 kernels.

Usage (inside the avx2 container, with the checkpoint mounted):
    python scripts/run_cpu_inference.py \
        --checkpoint /ckpt/gemma-3-1b-it-nanoquant.pt \
        --model_id google/gemma-3-1b-it \
        --kernel_type gemv \
        --prompt "Explain in one sentence why the sky is blue." \
        --max_new_tokens 64
"""

import argparse
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO / "src"), str(_REPO / "src" / "nanoquant" / "kernel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import binary_kernels  # noqa: F401, E402  (registers the CPU impls)


def _enable_fp32_attention():
    """Patch torch SDPA so bf16 attention runs its core in fp32.

    torch's CPU SDPA kernels are optimized for fp32; the bf16 path falls
    back to slow per-op upconversion. The attention core is pure activation
    math (no quantized weights), so casting Q/K/V to fp32 only increases
    precision. Patched at the torch.nn.functional level, which the
    transformers SDPA dispatch calls through an attribute lookup at runtime.
    """
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    state = {"n": 0}

    def fp32_sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        if query.dtype in (torch.bfloat16, torch.float16):
            if attn_mask is not None and attn_mask.is_floating_point():
                attn_mask = attn_mask.to(query.dtype).float()
            out = orig_sdpa(query.float(), key.float(), value.float(),
                            attn_mask=attn_mask, *args, **kwargs)
            state["n"] += 1
            if state["n"] == 1:
                print("[fp32-attn] active (first SDPA call cast to fp32)")
            return out.to(query.dtype)
        return orig_sdpa(query, key, value, attn_mask=attn_mask, *args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = fp32_sdpa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model_id", default="google/gemma-3-1b-it")
    ap.add_argument("--kernel_type", choices=["gemv", "gemm"], default="gemv")
    ap.add_argument("--prompt", default="Explain in one sentence why the sky is blue.")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    _enable_fp32_attention()

    from nanoquant.utils.load_utils import load_compressed_model, load_tokenizer

    t0 = time.time()
    model = load_compressed_model(
        model_name_or_path=args.model_id,
        checkpoint_path=args.checkpoint,
        seqlen=2048,
        device="cpu",
        dtype=torch.bfloat16,
    )
    print(f"[load] compressed model on CPU in {time.time() - t0:.1f}s")

    # wire the AVX2 kernels into every quantized layer
    t0 = time.time()
    n_layers = 0
    for module in model.modules():
        if type(module).__name__ == "NanoQuantLinear":
            module._prepare_kernel(kernel_type=args.kernel_type,
                                   dtype=torch.bfloat16)
            n_layers += 1
    print(f"[kernels] prepared {n_layers} NanoQuantLinear layers "
          f"({args.kernel_type}/AVX2) in {time.time() - t0:.1f}s")

    tokenizer = load_tokenizer(args.model_id)
    inputs = tokenizer(args.prompt, return_tensors="pt")

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
    elapsed = time.time() - t0
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    print(f"[generate] {n_new} new tokens in {elapsed:.2f}s "
          f"({n_new / max(elapsed, 1e-9):.2f} tok/s)\n")

    text = tokenizer.decode(out[0], skip_special_tokens=True)
    print("=" * 60)
    print(text)
    print("=" * 60)


if __name__ == "__main__":
    main()
