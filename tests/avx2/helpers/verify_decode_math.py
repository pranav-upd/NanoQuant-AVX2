# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""One-off validation of the bit-decode math the AVX2 kernels will use.

Verifies, against the production packers:
  1. GEMV 'half2' word decode: bit_pos(j) with L[2m]=15-m, L[2m+1]=31-m.
  2. Marlin packed-word decode (the inverse of pack_binary_marlin's
     reshape/permute/shift math) via pure index arithmetic.

Run: python tests/avx2/helpers/verify_decode_math.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from nanoquant.kernel import utils as _u


def _eager(fn):
    """Unwrap @torch.compile so this runs without a C++ toolchain."""
    return getattr(fn, "_torchdynamo_orig_callable", fn)


pack_binary_gemv = _eager(_u.pack_binary_gemv)
pack_binary_marlin = _eager(_u.pack_binary_marlin)


def decode_gemv_word(word: int, j0: int):
    """Decode 8 consecutive chunk-local positions j0..j0+7 of one word."""
    L = [j for i in reversed(range(16)) for j in [i, i + 16]]
    return [(1 - 2 * ((word >> L[j0 + j]) & 1)) for j in range(8)]


def decode_marlin_word(words, o, k, out_features, k_dim):
    """Decode one Marlin packed word (kw, ow) -> 32 (o, k) -> sign values.

    Inverse of pack_binary_marlin:
      reshape (o//64, 4(o16), 2(o8), 8(o1), k//16, 2(r8), 4(r2), 2(r1))
      permute (tile_red, tile_out, o1, r2, o16, r1, o8, r8)
      bit p (p = 8a+4b+2c+d over o16,r1,o8,r8) goes to bit
      exp = 15 - (2c+d) + 16b - 4a   (a=o16, b=r1, c=o8, d=r8)
    Coordinates: o = tile_out*64 + a*16 + c*8 + o1 ; k = kw*16 + d*8 + r2*2 + b
    """
    kw, ow = k, o  # here o/k are the word coords
    tile_out = ow // 32
    o1 = (ow % 32) // 4
    r2 = ow % 4
    signs = {}
    for p in range(32):
        a, b, c, d = p // 8, (p // 4) % 2, (p // 2) % 2, p % 2
        exp = 15 - (2 * c + d) + 16 * b - 4 * a
        bit = (words[kw, ow] >> exp) & 1
        oo = tile_out * 64 + a * 16 + c * 8 + o1
        kk = kw * 16 + d * 8 + r2 * 2 + b
        signs[(oo, kk)] = 1 - 2 * bit
    return signs


def main():
    g = torch.Generator().manual_seed(0)

    # --- 1. GEMV half2 decode ---
    ok = True
    for trial in range(50):
        R, N = 4, 64
        signs = torch.where(torch.randint(0, 2, (R, N), generator=g) == 0,
                            torch.full((R, N), -1, dtype=torch.int8),
                            torch.ones((R, N), dtype=torch.int8))
        packed = pack_binary_gemv(signs, method="half2")
        for r in range(R):
            for w in range(N // 32):
                word = int(packed[r, w]) & 0xffffffff
                for j0 in (0, 8, 16, 24):
                    dec = decode_gemv_word(word, j0)
                    ref = [int(signs[r, w * 32 + j0 + j]) for j in range(8)]
                    if dec != ref:
                        ok = False
                        print(f"GEMV MISMATCH trial={trial} r={r} w={w} j0={j0}: "
                              f"{dec} != {ref}")
    print("GEMV half2 decode:", "OK" if ok else "FAILED")

    # --- 2. Marlin word decode ---
    ok2 = True
    for trial in range(20):
        O, K = 128, 256  # out_features, k_dim (both satisfy packer constraints)
        W = torch.where(torch.randint(0, 2, (O, K), generator=g) == 0,
                        torch.full((O, K), -1, dtype=torch.int8),
                        torch.ones((O, K), dtype=torch.int8))
        s_in = torch.rand(K, dtype=torch.float16)
        s_out = torch.rand(O, dtype=torch.float16)
        bits, s_in_m, s_out_m, ws = pack_binary_marlin(W, s_in, s_out)
        assert bits.shape == (K // 16, O // 2), bits.shape
        recovered = torch.empty((O, K), dtype=torch.int8)
        for kw in range(K // 16):
            for ow in range(O // 2):
                word = int(bits[kw, ow]) & 0xffffffff
                dec = decode_marlin_word(bits, ow, kw, O, K)
                for (oo, kk), s in dec.items():
                    recovered[oo, kk] = s
        if not torch.equal(recovered, W):
            bad = (recovered != W).sum().item()
            ok2 = False
            print(f"MARLIN MISMATCH trial={trial}: {bad}/{O*K} wrong")
            bo, bk = (recovered != W).nonzero()[0].tolist()
            print(f"  first wrong at o={bo} k={bk}: got {recovered[bo, bk]} "
                  f"want {W[bo, bk]}")
    print("Marlin word decode:", "OK" if ok2 else "FAILED")


if __name__ == "__main__":
    main()
