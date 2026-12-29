# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Bisect probe v2: proper {-1,+1} matrices (torch.eye is NOT +-1!)."""
import sys

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/src/nanoquant/kernel")

import torch

import binary_kernels  # noqa: F401
from nanoquant.kernel.utils import pack_binary_gemv

N = R = M = 32
F = torch.float16
OP = torch.ops.binary_kernels.nanoquant_dyn_forward
ONES = lambda *s: torch.ones(*s, dtype=F)  # noqa: E731


def run(x, s_g, V, s_m, U, s_h):
    return OP(x, s_g, pack_binary_gemv(V, method="half2"), s_m,
              pack_binary_gemv(U, method="half2"), s_h)


def signs(*shape, flips=None):
    t = torch.ones(shape, dtype=torch.int8)
    for (i, j) in (flips or []):
        t[i, j] = -1
    return t


x1 = torch.zeros((1, N), dtype=F); x1[0, 5] = 1.0
xall = torch.ones((1, N), dtype=F)

# A: all +1 -> interm[r]=1 -> y[m]=R=32
y = run(x1, ONES(N), signs(R, N), ONES(R), signs(M, R), ONES(M))
print("A  y[5] =", y[0, 5].item(), "(want 32)")

# B: scale_mid = 2 -> interm=2 -> y=64
y = run(x1, ONES(N), signs(R, N), 2 * ONES(R), signs(M, R), ONES(M))
print("B  y[5] =", y[0, 5].item(), "(want 64)")

# C: V row5 all -1 -> interm[5]=-1 -> y = 31*1 + (-1) = 30
V = signs(R, N, flips=[(5, None)])
V[5, :] = -1
y = run(x1, ONES(N), V, ONES(R), signs(M, R), ONES(M))
print("C  y[5] =", y[0, 5].item(), "(want 30)")

# D: U row5 all -1 -> y[5] = -32
U = signs(M, R)
U[5, :] = -1
y = run(xall, ONES(N), signs(R, N), ONES(R), U, ONES(M))
print("D  y[5] =", y[0, 5].item(), "(want -32)")

# E: scale_g = 2, x all ones -> interm=2 -> y = 64
y = run(xall, 2 * ONES(N), signs(R, N), ONES(R), signs(M, R), ONES(M))
print("E  y[5] =", y[0, 5].item(), "(want 64)")

# F: U = 2*eye-1, x one-hot -> y[m] = interm[m] - sum_{r!=m} interm[r]
#    interm all 1 -> y[m] = 1 - 31 = -30 for all m
U = torch.eye(M, dtype=torch.int8) * 2 - 1
y = run(x1, ONES(N), signs(R, N), ONES(R), U, ONES(M))
print("F  y[5] =", y[0, 5].item(), "(want -30)")
