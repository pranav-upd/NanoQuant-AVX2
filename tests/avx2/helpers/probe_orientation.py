# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Determine the true V orientation in the Marlin path against CUDA goldens."""
import sys

sys.path.insert(0, "/repo")
sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/src/nanoquant/kernel")
sys.path.insert(0, "/repo/tests/avx2")

import torch

cases = torch.load("/repo/tests/avx2/goldens/gemm_golden.pt", weights_only=False)
case = cases[0]
print("case meta:", case["meta"])

t = case["tensors"]
x, s_g, s_l, s_h = t["x"], t["s_g"], t["s_l"], t["s_h"]
y_cuda = case["y_cuda"].double()

# recover the sign matrices from the case (stored unpacked in "case" dict?
# goldens store only packed tensors + y_cuda + meta). Use V from meta shapes:
# decode from the packed bits with the verified formula.
from nanoquant.kernel import utils as packers

N, R, M = case["meta"]["N"], case["meta"]["R"], case["meta"]["M"]


def decode_marlin(bits, o, k):
    out = torch.empty((o, k), dtype=torch.int8)
    for kw in range(k // 16):
        for ow in range(o // 2):
            w = int(bits[kw, ow]) & 0xffffffff
            tile_out, o1, r2 = ow // 32, (ow % 32) // 4, ow % 4
            for p in range(32):
                a, b, c, d = p // 8, (p // 4) % 2, (p // 2) % 2, p % 2
                exp = 15 - (2 * c + d) + 16 * b - 4 * a
                bit = (w >> exp) & 1
                out[tile_out * 64 + a * 16 + c * 8 + o1,
                    kw * 16 + d * 8 + r2 * 2 + b] = 1 - 2 * bit
    return out


V_dec = decode_marlin(t["V_bits"], R, N).double()  # (R, N) as packed from V.T
U_dec = decode_marlin(t["U_bits"], M, R).double()  # (M, R)

imm_A = ((x.double() * s_g.double()) @ V_dec.T) * s_l.double()   # oracle conv
imm_B = ((x.double() * s_g.double()) @ V_dec) * s_l.double()     # x @ V

y_A = (imm_A @ U_dec.T) * s_h.double()
y_B = (imm_B @ U_dec.T) * s_h.double()
# variant: U consumed as (R, M)-oriented
y_C = (imm_A @ U_dec) * s_h.double()
y_D = (imm_B @ U_dec) * s_h.double()

for name, y in (("A x@V.T, U.T", y_A), ("B x@V,   U.T", y_B),
                ("C x@V.T, U", y_C), ("D x@V,   U", y_D)):
    d = (y - y_cuda).abs().max().item()
    print(f"{name}: max|y - y_cuda| = {d:.6f}")
