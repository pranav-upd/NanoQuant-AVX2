# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Locate decode mismatches for (256,256) packed weights."""
import sys

sys.path.insert(0, "/repo")
sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/src/nanoquant/kernel")
sys.path.insert(0, "/repo/tests/avx2")

import torch

from nanoquant.kernel import utils as packers

g = torch.Generator().manual_seed(7)
O, K = 256, 256
W = torch.where(torch.randint(0, 2, (O, K), generator=g) == 0,
                torch.full((O, K), -1, dtype=torch.int8),
                torch.ones((O, K), dtype=torch.int8))
s_in = torch.rand(K, dtype=torch.float16)
s_out = torch.rand(O, dtype=torch.float16)
bits, _, _, _ = packers.pack_binary_marlin(W, s_in, s_out)
print("bits shape:", tuple(bits.shape), "(expect (K//16, O//2) = (16, 128))")

recovered = torch.empty((O, K), dtype=torch.int8)
for kw in range(K // 16):
    for ow in range(O // 2):
        w = int(bits[kw, ow]) & 0xffffffff
        tile_out, o1, r2 = ow // 32, (ow % 32) // 4, ow % 4
        for p in range(32):
            a, b, c, d = p // 8, (p // 4) % 2, (p // 2) % 2, p % 2
            exp = 15 - (2 * c + d) + 16 * b - 4 * a
            bit = (w >> exp) & 1
            recovered[tile_out * 64 + a * 16 + c * 8 + o1,
                      kw * 16 + d * 8 + r2 * 2 + b] = 1 - 2 * bit

bad = (recovered != W)
print("mismatches:", int(bad.sum()), "/", O * K)
pos = bad.nonzero()[:5]
for oo, kk in pos.tolist():
    print(f"  mismatch at o={oo} k={kk}: decoded {recovered[oo,kk].item()} "
          f"true {W[oo,kk].item()}")
