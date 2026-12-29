# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run a kernel op in a fresh subprocess with a controlled environment.

Used by the thread-invariance tests (phase 3/4): OpenMP reads OMP_NUM_THREADS
at first use, so thread-count sweeps must happen in separate processes. Each
run receives a saved case dict (torch.save) and writes back the output tensor
plus a hash; the parent compares bitwise.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def _ensure_import_paths():
    repo_root = Path(__file__).resolve().parents[4]
    for p in (str(repo_root / "src"), str(repo_root / "src" / "nanoquant" / "kernel")):
        if p not in sys.path:
            sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, help="torch.save'd case dict")
    ap.add_argument("--out", required=True, help="where to write the output tensor")
    ap.add_argument("--op", choices=["gemv", "gemm"], required=True)
    args = ap.parse_args()

    _ensure_import_paths()

    import torch  # noqa: F401  (loads libc10 etc. before the extension)

    import binary_kernels  # noqa: F401  (registers dispatcher impls)

    case = torch.load(args.case, weights_only=False)
    tensors = case["tensors"]

    if args.op == "gemv":
        y = torch.ops.binary_kernels.nanoquant_dyn_forward(
            tensors["x"], tensors["scale_pre"], tensors["V_bits"],
            tensors.get("scale_mid"), tensors["U_bits"], tensors["scale_post"],
            **case.get("cfg", {}),
        )
    else:
        y = torch.ops.binary_kernels.marlin_nanoquant_forward(
            tensors["x"], tensors["V_bits"], tensors["U_bits"],
            tensors["s_g"], tensors["s_l"], tensors["s_h"], tensors["workspace"],
        )

    y = y.contiguous().cpu()
    torch.save(y, args.out)

    digest = hashlib.sha256(y.view(torch.uint8).numpy().tobytes()).hexdigest()
    meta = {"dtype": str(y.dtype), "shape": list(y.shape), "sha256": digest}
    with open(args.out + ".meta.json", "w") as f:
        json.dump(meta, f)


if __name__ == "__main__":
    main()
