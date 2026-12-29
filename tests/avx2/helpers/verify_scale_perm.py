# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Verify the inverse of the Marlin scale permutations (direct permute)."""
import torch

torch.manual_seed(0)


def permute_scale_in(s):
    return s.reshape(s.numel() // 16, 2, 4, 2).permute(0, 2, 1, 3).reshape(-1)


def permute_scale_out(s):
    return s.reshape(s.numel() // 32, 4, 4, 2).permute(0, 2, 1, 3).reshape(-1)


# scale_in: permuted dims (4, 2, 2): p = j*4 + i*2 + l -> original q = i*8 + j*2 + l
n = 256
s = torch.rand(n)
ps = permute_scale_in(s)
inv = torch.empty_like(s)
for pg in range(n):
    grp, p = pg // 16, pg % 16
    l = p % 2
    t = p // 2
    i, j = t % 2, t // 2
    inv[grp * 16 + i * 8 + j * 2 + l] = ps[pg]
print("scale_in inverse ok:", torch.equal(inv, s))

# scale_out: permuted dims (4, 4, 2): p = j*8 + i*2 + l -> original q = i*8 + j*2 + l
m = 256
s2 = torch.rand(m)
ps2 = permute_scale_out(s2)
inv2 = torch.empty_like(s2)
for pg in range(m):
    grp, p = pg // 32, pg % 32
    l = p % 2
    t = p // 2
    i, j = t % 4, t // 4
    inv2[grp * 32 + i * 8 + j * 2 + l] = ps2[pg]
print("scale_out inverse ok:", torch.equal(inv2, s2))
