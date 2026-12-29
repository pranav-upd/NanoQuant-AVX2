# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Controlled Marlin GEMM probe (avx2 container)."""
import sys

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/src/nanoquant/kernel")

import torch

import binary_kernels  # noqa: F401
from nanoquant.kernel.utils import pack_binary_marlin_fused

N = R = M = 256  # in, rank, out
F = torch.float16
OP = torch.ops.binary_kernels.marlin_nanoquant_forward
ONES = lambda n: torch.ones(n, dtype=F)  # noqa: E731


def signs(*shape, flips=None):
    t = torch.ones(shape, dtype=torch.int8)
    for (i, j) in (flips or []):
        t[i, j] = -1
    return t


def run(x, s_g, V, s_l, U, s_h):
    Vb, Ub, sg, sl, sh, ws = pack_binary_marlin_fused(
        V.T.contiguous(), U.T.contiguous(), s_g, s_l, s_h)
    return OP(x, Vb, Ub, sg, sl, sh, ws)


# A: x one-hot at k0=100, all scales 1, all signs +1
#    imm[r] = s_g[k0]*sign = 1 ; y[n] = sum_r sign(U[n,r])*imm[r] = R = 256
x = torch.zeros((1, N), dtype=F); x[0, 100] = 1.0
y = run(x, ONES(N), signs(R, N), ONES(R), signs(M, R), ONES(M))
print("A  y[0,:4] =", y[0, :4].tolist(), "(want 256)")

# B: flip U[n=7, r=3] -> y[7] = 254, others 256
U = signs(M, R, flips=[(7, 3)])
y = run(x, ONES(N), signs(R, N), ONES(R), U, ONES(M))
print("B  y[7] =", y[0, 7].item(), "(want 254)")

# C: flip V[r=3, k=100] -> imm[3] = -1 -> y[n] = 254 (U all +1)
V = signs(R, N, flips=[(3, 100)])
y = run(x, ONES(N), V, ONES(R), signs(M, R), ONES(M))
print("C  y[0,:2] =", y[0, :2].tolist(), "(want 254)")

# D: s_g[k0] = 2 -> imm = 2 -> y = 512
y = run(x, 2 * ONES(N), signs(R, N), ONES(R), signs(M, R), ONES(M))
print("D  y[0,:2] =", y[0, :2].tolist(), "(want 512)")

# E: s_l (scale_mid) = 2 -> y = 512
y = run(x, ONES(N), signs(R, N), 2 * ONES(R), signs(M, R), ONES(M))
print("E  y[0,:2] =", y[0, :2].tolist(), "(want 512)")

# F: s_h = 2 -> y = 512
y = run(x, ONES(N), signs(R, N), ONES(R), signs(M, R), 2 * ONES(M))
print("F  y[0,:2] =", y[0, :2].tolist(), "(want 512)")
