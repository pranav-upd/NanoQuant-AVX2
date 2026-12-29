# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Verify packed U bits (identity matrix) as seen by the kernel."""
import sys

sys.path.insert(0, "/repo/src")
sys.path.insert(0, "/repo/src/nanoquant/kernel")

import torch

from nanoquant.kernel.utils import pack_binary_gemv

M = R = 32
U = torch.eye(M, dtype=torch.int8)
Ub = pack_binary_gemv(U, method="half2")
print("Ub shape:", tuple(Ub.shape), "dtype:", Ub.dtype)
for m in (0, 1, 5, 31):
    print(f"U row {m}: word = {hex(int(Ub[m, 0]) & 0xffffffff)}")
V = torch.ones((R, 32), dtype=torch.int8)
V[5, :] = -1
Vb = pack_binary_gemv(V, method="half2")
print("Vb[5]:", hex(int(Vb[5, 0]) & 0xffffffff), "(expect 0xffffffff)")
