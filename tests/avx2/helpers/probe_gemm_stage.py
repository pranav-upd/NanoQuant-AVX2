# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Stage-wise random-data Marlin probe: isolates unpack vs stage2."""
import sys

sys.path.insert(0, "/repo")
sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/src/nanoquant/kernel")
sys.path.insert(0, "/repo/tests/avx2")

import torch

import binary_kernels  # noqa: F401
from helpers import oracle
from nanoquant.kernel import utils as packers

N, R = 256, 256
g = torch.Generator().manual_seed(7)

V = torch.where(torch.randint(0, 2, (R, N), generator=g) == 0,
                torch.full((R, N), -1, dtype=torch.int8),
                torch.ones((R, N), dtype=torch.int8))
s_g = (torch.randn(N, generator=g) * 0.25).half()
s_l = (torch.randn(R, generator=g) * 0.25).half()
s_h = (torch.randn(R, generator=g) * 0.25).half()
x = torch.randn((1, N), generator=g).half()

# stage 1 packing: weight from V_sign.T = (R, N)
bits, s_g_m, s_l_m, ws_size = packers.pack_binary_marlin(V.T.contiguous(), s_g, s_l)
assert bits.shape == (N // 16, R // 2), bits.shape
ws = torch.zeros(max(ws_size, R // 128 * 32), dtype=torch.int32)

imm = torch.ops.binary_kernels.marlin_onebit_forward(
    x, bits, s_g_m, s_l_m, ws)

# expected stage 1 via the VERIFIED python decode
def decode_marlin(bits, o, k):
    out = torch.empty((o, k), dtype=torch.int8)
    words = (k + 31) >> 5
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

V_dec = decode_marlin(bits, R, N)  # (R, N) signs as consumed by stage 1
ref_imm = ((x.double() * s_g.double()) @ V_dec.double().T) * s_l.double()

print("imm[:4] =", [round(v, 4) for v in imm[0, :4].tolist()])
print("ref [:4] =", [round(v, 4) for v in ref_imm[0, :4].tolist()])
print("max abs diff:", (imm.double() - ref_imm).abs().max().item())
print("decode roundtrip ok:", torch.equal(V_dec, V))
