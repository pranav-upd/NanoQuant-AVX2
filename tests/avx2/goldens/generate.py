# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Generate golden test cases by running the (untouched) CUDA kernels.

Run this ONCE on a GPU machine (the `gold` docker service):

    python tests/avx2/goldens/generate.py

It produces, under tests/avx2/goldens/:

    gemv_golden.pt   list of decode-path cases + CUDA outputs
    gemm_golden.pt   list of prefill-path cases + CUDA Marlin outputs
    manifest.json    environment note

Every case stores CPU-resident inputs (including the packed bits, which are
produced by the production packers) so the CPU-only AVX2 image can replay
them without a GPU. The CUDA output is the gold; the fp64 oracle output is
stored alongside for local sanity checks.
"""

import json
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
for _p in (str(_REPO / "src"), str(_REPO / "src" / "nanoquant" / "kernel"), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GOLDENS_DIR = _HERE
SEED = 42

# (N, R, M, seqlen, dtype, use_scale_mid)
GEMV_SHAPES = [
    (64, 32, 64, 1, torch.float16, True),
    (64, 32, 64, 1, torch.float16, False),
    (128, 64, 128, 1, torch.float16, True),
    (128, 64, 128, 3, torch.float16, True),
    (256, 128, 64, 1, torch.float16, True),
    (256, 128, 128, 2, torch.float16, True),
    (128, 256, 128, 1, torch.float16, True),
    (128, 256, 128, 1, torch.bfloat16, True),
    (64, 32, 64, 1, torch.bfloat16, False),
    (512, 128, 128, 4, torch.float16, True),
]

# (N, R, M, batch, dtype)
GEMM_SHAPES = [
    (256, 256, 256, 1, torch.float16),
    (256, 256, 256, 3, torch.float16),
    (256, 256, 256, 16, torch.float16),
    (256, 256, 256, 17, torch.float16),
    (256, 256, 256, 64, torch.float16),
    (256, 256, 256, 128, torch.float16),
    (512, 256, 256, 32, torch.float16),
    (256, 256, 256, 16, torch.bfloat16),
]


def generate_gemv():
    from helpers import oracle
    from helpers import kernel_access

    cases = []
    for i, (N, R, M, seqlen, dtype, use_mid) in enumerate(GEMV_SHAPES):
        torch.manual_seed(SEED + i)
        case = oracle.make_gemv_case(N, R, M, seqlen, dtype=dtype, seed=SEED + i,
                                     use_scale_mid=use_mid)
        packed = oracle.pack_gemv_case(case, ORACLE_PACKERS)

        dev = "cuda"
        y = kernel_access.gemv_forward(
            packed["x"].to(dev), packed["scale_pre"].to(dev),
            packed["V_bits"].to(dev), packed["scale_mid"].to(dev)
            if packed["scale_mid"] is not None else None,
            packed["U_bits"].to(dev), packed["scale_post"].to(dev),
        )
        y_cpu = y.detach().cpu().contiguous()

        y_ref = oracle.reference_forward(
            case["x"], case["scale_pre"], case["V"], case["scale_mid"],
            case["U"], case["scale_post"],
        )
        cases.append({
            "meta": {"kind": "gemv", "N": N, "R": R, "M": M, "seqlen": seqlen,
                     "dtype": str(dtype), "use_scale_mid": use_mid,
                     "seed": SEED + i},
            "tensors": {k: v for k, v in packed.items()},
            "y_cuda": y_cpu,
            "y_oracle64": y_ref.to(torch.float32),
        })
        print(f"[gemv] case {i}: N={N} R={R} M={M} seq={seqlen} {dtype} "
              f"mid={use_mid} -> max|y|={y_cpu.abs().max().item():.3f}")
    return cases


def generate_gemm():
    from helpers import oracle
    from helpers import kernel_access

    cases = []
    for i, (N, R, M, batch, dtype) in enumerate(GEMM_SHAPES):
        torch.manual_seed(SEED + 1000 + i)
        case = oracle.make_gemm_case(N, R, M, batch, dtype=dtype, seed=SEED + 1000 + i)
        packed = oracle.pack_gemm_case(case, ORACLE_PACKERS)

        dev = "cuda"
        y = kernel_access.gemm_forward(
            packed["x"].to(dev), packed["V_bits"].to(dev), packed["U_bits"].to(dev),
            packed["s_g"].to(dev), packed["s_l"].to(dev), packed["s_h"].to(dev),
            packed["workspace"].to(dev),
        )
        y_cpu = y.detach().cpu().contiguous()

        y_ref = oracle.reference_forward(
            case["x"], case["scale_pre"], case["V"], case["scale_mid"],
            case["U"], case["scale_post"],
        )
        cases.append({
            "meta": {"kind": "gemm", "N": N, "R": R, "M": M, "batch": batch,
                     "dtype": str(dtype), "seed": SEED + 1000 + i},
            "tensors": {k: v for k, v in packed.items()},
            "y_cuda": y_cpu,
            "y_oracle64": y_ref.to(torch.float32),
        })
        print(f"[gemm] case {i}: N={N} R={R} M={M} batch={batch} {dtype} "
              f"-> max|y|={y_cpu.abs().max().item():.3f}")
    return cases


if __name__ == "__main__":
    if not torch.cuda.is_available():
        sys.exit("CUDA required: this script must run on the GPU (gold) machine.")

    # Importing the extension registers the binary_kernels ops with the
    # dispatcher (TORCH_LIBRARY runs at module load).
    import binary_kernels  # noqa: F401

    from nanoquant.kernel import utils as ORACLE_PACKERS  # noqa: N806

    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)

    gemv_cases = generate_gemv()
    torch.save(gemv_cases, GOLDENS_DIR / "gemv_golden.pt")
    print(f"[OK] wrote {len(gemv_cases)} gemv cases -> gemv_golden.pt")

    gemm_cases = generate_gemm()
    torch.save(gemm_cases, GOLDENS_DIR / "gemm_golden.pt")
    print(f"[OK] wrote {len(gemm_cases)} gemm cases -> gemm_golden.pt")

    manifest = {
        "seed": SEED,
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
    }
    with open(GOLDENS_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("[OK] wrote manifest.json")
