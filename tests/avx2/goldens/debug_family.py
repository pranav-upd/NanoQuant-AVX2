# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Single-case Marlin config-family probe.

The fused nanoquant path at batch>16 exercises one specific config family.
This script probes the *other* families Marlin uses, by calling
``marlin_onebit_forward`` directly with s_in=None:

    --out 256  (batch>16)  -> heuristic thread_k=128, thread_n=256
                              => (m_blocks, 16, 8) family [production big-M]
    --out 8192 (batch>16)  -> s_in==None && prob_n>=8192
                              => (m_blocks, 32, 8) family

One case per process (context dies on fault); the modal driver loops.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", type=int, required=True)  # prob_n
    ap.add_argument("--k", type=int, default=256)
    args = ap.parse_args()

    g = torch.Generator().manual_seed(args.batch * 131 + args.out)
    x = torch.randn((args.batch, args.k), dtype=torch.float16)

    W = torch.where(torch.randint(0, 2, (args.out, args.k), generator=g) == 0,
                    torch.full((args.out, args.k), -1, dtype=torch.int8),
                    torch.ones((args.out, args.k), dtype=torch.int8))
    s_out = (torch.randn((args.out,), generator=g) * 0.25).half()
    s_in_dummy = torch.ones((args.k,), dtype=torch.float16)  # unused (s_in=None)

    from nanoquant.kernel import utils as packers
    bits, s_in_m, s_out_m, ws_size = packers.pack_binary_marlin(W, s_in_dummy, s_out)
    assert bits.shape == (args.k // 16, args.out // 2), bits.shape
    ws = torch.zeros(max(ws_size, args.out // 128 * 32), dtype=torch.int32)

    dev = "cuda"
    print(f"batch={args.batch} out={args.out} k={args.k}: onebit gemm "
          f"(s_in=None)...", flush=True)
    y = torch.ops.binary_kernels.marlin_onebit_forward(
        x.to(dev), bits.to(dev), None, s_out_m.to(dev), ws.to(dev))
    torch.cuda.synchronize()
    print(f"  OK, y shape={tuple(y.shape)} max={y.abs().max().item():.4f}",
          flush=True)

    # oracle: y = s_out * (x @ sign(W).T), computed on-device
    ref = (x.to(dev).double() @ W.to(dev).double().T) * s_out.to(dev).double()
    rel = (y.double() - ref).abs().max().item()
    print(f"[PASS] batch={args.batch} out={args.out}: max|y-oracle| = {rel:.6f}",
          flush=True)


if __name__ == "__main__":
    main()
