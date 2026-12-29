# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Single-batch Marlin repro: run one GEMM case and exit.

Used by the sweep driver (modal_gold.debug / debug_gemm_sweep) which spawns
one process per batch size, because an illegal-instruction fault kills the
CUDA context. With CUDA_LAUNCH_BLOCKING=1 the fault surfaces at the exact
launching call.
"""

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent),
           str(_HERE.parents[2] / "src"),
           str(_HERE.parents[2] / "src" / "nanoquant" / "kernel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import binary_kernels  # noqa: F401, E402
from helpers import oracle  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--R", type=int, default=256)
    ap.add_argument("--M", type=int, default=256)
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    args = ap.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    case = oracle.make_gemm_case(args.N, args.R, args.M, args.batch,
                                 dtype=dtype, seed=args.batch)
    from nanoquant.kernel import utils as packers
    packed = oracle.pack_gemm_case(case, packers)
    dev = "cuda"

    print(f"batch={args.batch} (tot_m_blocks={-(-args.batch // 16)}): "
          f"stage 1...", flush=True)
    imm = torch.ops.binary_kernels.marlin_onebit_forward(
        packed["x"].to(dev), packed["V_bits"].to(dev),
        packed["s_g"].to(dev), packed["s_l"].to(dev),
        packed["workspace"].to(dev))
    torch.cuda.synchronize()
    print(f"  stage1 OK (imm max={imm.abs().max().item():.4f})", flush=True)

    print(f"batch={args.batch}: stage 2...", flush=True)
    y = torch.ops.binary_kernels.marlin_onebit_forward(
        imm, packed["U_bits"].to(dev), None, packed["s_h"].to(dev),
        packed["workspace"].to(dev))
    torch.cuda.synchronize()
    print(f"  stage2 OK (y max={y.abs().max().item():.4f})", flush=True)

    ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                                   case["scale_mid"], case["U"],
                                   case["scale_post"]).to(y.device)
    rel = (y.float() - ref.float()).abs().max().item()
    print(f"[PASS] batch={args.batch}: fused OK, max|y-oracle| = {rel:.6f}",
          flush=True)


if __name__ == "__main__":
    main()
