# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Minimal GEMV probe with fully controlled inputs (run in the avx2 container)."""
import sys
from pathlib import Path

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/src/nanoquant/kernel")

import torch

import binary_kernels  # noqa: F401  (registers CPU impls)
from nanoquant.kernel.utils import pack_binary_gemv

N = R = M = 32
x = torch.zeros((1, N), dtype=torch.float16)
x[0, 5] = 1.0
s_g = torch.ones(N, dtype=torch.float16)
s_m = torch.ones(R, dtype=torch.float16)
s_h = torch.ones(M, dtype=torch.float16)
V = torch.ones((R, N), dtype=torch.int8)
U = torch.eye(M, dtype=torch.int8)
Vb = pack_binary_gemv(V, method="half2")
Ub = pack_binary_gemv(U, method="half2")

y = torch.ops.binary_kernels.nanoquant_dyn_forward(x, s_g, Vb, s_m, Ub, s_h)
print("y shape:", tuple(y.shape))
print("y =", [round(v, 4) for v in y[0].tolist()])
print("expect: y[5] = 1.0 (scaled), rest ~0")
