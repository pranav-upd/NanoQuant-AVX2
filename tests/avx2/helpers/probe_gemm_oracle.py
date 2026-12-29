# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Replicate phase-4 oracle test with debug output (avx2 container)."""
import sys

sys.path.insert(0, "/repo")
sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/src/nanoquant/kernel")
sys.path.insert(0, "/repo/tests/avx2")

import torch

import binary_kernels  # noqa: F401
from helpers import oracle, kernel_access as K

N, R, M, batch = 256, 256, 256, 1
case = oracle.make_gemm_case(N, R, M, batch, dtype=torch.float16, seed=batch)
packed = oracle.pack_gemm_case(case, __import__("nanoquant.kernel.utils",
                                            fromlist=["utils"]))

y = K.gemm_forward(packed["x"], packed["V_bits"], packed["U_bits"],
                   packed["s_g"], packed["s_l"], packed["s_h"],
                   packed["workspace"])

ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                               case["scale_mid"], case["U"], case["scale_post"])
print("kernel[0,:6] =", [round(v, 4) for v in y[0, :6].tolist()])
print("oracle[0,:6] =", [round(v, 4) for v in ref[0, :6].tolist()])
print("max|y| =", y.abs().max().item(), " max|ref| =", ref.abs().max().item())

# also compare against a pure-torch fused equivalent (no interm quantization)
t = case["x"].double() * case["scale_pre"].double()
imm = (t @ case["V"].double().T) * case["scale_mid"].double()
y2 = (imm @ case["U"].double().T) * case["scale_post"].double()
print("pure  [0,:6] =", [round(v, 4) for v in y2[0, :6].tolist()])
