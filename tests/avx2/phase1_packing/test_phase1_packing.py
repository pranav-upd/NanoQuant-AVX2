# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 — packing contract tests (pure PyTorch, no kernel needed).

These tests pin the exact bit conventions the CPU kernels must consume:

  * ``pack_binary_gemv(method="half2")``: chunk-local element j of a 32-wide
    word lives at bit ``[15, 31, 14, 30, ..., 0, 16][j]``; bit set = weight -1,
    bit clear = weight +1; padding is +1 (bit clear).
  * ``pack_binary_marlin(_fused)``: Marlin tile permutation, rank padded to
    256 with +1 signs and zero scale_mid.
"""

import pytest
import torch

import conftest as C

pytestmark = pytest.mark.phase1

HALF2_BIT_POS = [j for i in reversed(range(16)) for j in [i, i + 16]]


def signs(*shape, seed=0, p_neg=0.5):
    g = torch.Generator().manual_seed(seed)
    return torch.where(
        torch.rand(shape, generator=g) < p_neg,
        torch.full(shape, -1, dtype=torch.int8),
        torch.ones(shape, dtype=torch.int8),
    )


class TestGemvRoundTrip:
    @pytest.mark.parametrize("n_rows,n_cols", [
        (1, 32), (3, 32), (7, 64), (16, 33), (5, 63), (129, 96),
        (2, 1), (1, 8), (4, 4096), (33, 32),
    ])
    @pytest.mark.parametrize("method", ["lsb_first", "half2"])
    def test_round_trip(self, packers, n_rows, n_cols, method):
        t = signs(n_rows, n_cols, seed=n_rows * 131 + n_cols)
        packed = packers.pack_binary_gemv(t, method=method)
        assert packed.dtype == torch.int32
        assert packed.shape == (n_rows, (n_cols + 31) // 32)
        back = packers.unpack_binary_gemv(packed, (n_rows, n_cols), method=method)
        assert torch.equal(back, t), f"round-trip failed for {n_rows}x{n_cols} {method}"

    def test_all_plus_and_all_minus(self, packers):
        for value, word in ((1, 0), (-1, -1)):  # all -1 => all bits set => 0xffffffff
            t = torch.full((1, 32), value, dtype=torch.int8)
            packed = packers.pack_binary_gemv(t, method="lsb_first")
            assert int(packed[0, 0]) == word

    def test_bit_popcount_matches_minus_ones(self, packers):
        t = signs(8, 512, seed=7)
        packed = packers.pack_binary_gemv(t, method="lsb_first")
        n_minus = int((t == -1).sum())
        # count set bits over all words
        words = packed.to(torch.int64) & 0xffffffff
        popcnt = sum(bin(int(w)).count("1") for w in words.flatten().tolist())
        assert popcnt == n_minus


class TestGemvBitOrder:
    """Pin the exact half2 bit mapping the CUDA GEMV kernels index by."""

    def test_spike_lsb_first(self, packers):
        # single -1 at chunk-local position j -> single bit at position j
        for j in (0, 1, 15, 16, 31):
            t = torch.ones((1, 32), dtype=torch.int8)
            t[0, j] = -1
            packed = packers.pack_binary_gemv(t, method="lsb_first")
            got = int(packed[0, 0]) & 0xffffffff  # int32 words are 2's complement
            assert got == (1 << j), f"lsb spike failed at j={j}: {got:#x}"

    def test_spike_half2(self, packers):
        # single -1 at chunk-local position j -> bit at HALF2_BIT_POS[j]
        for j in (0, 1, 7, 15, 16, 17, 30, 31):
            t = torch.ones((1, 32), dtype=torch.int8)
            t[0, j] = -1
            packed = packers.pack_binary_gemv(t, method="half2")
            got = int(packed[0, 0]) & 0xffffffff  # int32 words are 2's complement
            assert got == (1 << HALF2_BIT_POS[j]), f"half2 spike failed at j={j}: {got:#x}"

    def test_word_indexing(self, packers):
        # word w covers columns [32w, 32w+32)
        t = torch.ones((1, 128), dtype=torch.int8)
        t[0, 100] = -1
        packed = packers.pack_binary_gemv(t, method="lsb_first")
        assert packed.shape == (1, 4)
        assert int(packed[0, 3]) == (1 << 4), "column 100 -> word 3, bit 4"
        assert int(packed[0, 0]) == 0 and int(packed[0, 1]) == 0 and int(packed[0, 2]) == 0

    def test_padding_is_plus_one(self, packers):
        # padding columns are +1 => bit clear; a fully -1 row padded to 64
        t = torch.full((1, 40), -1, dtype=torch.int8)
        packed = packers.pack_binary_gemv(t, method="lsb_first")
        # bits for columns 40..63 must be 0: mask them out of word 1
        word1 = int(packed[0, 1]) & 0xffffffff
        assert word1 & ~((1 << 8) - 1) == 0, "pad bits must be clear (+1 weights)"

    def test_methods_differ(self, packers):
        t = signs(4, 64, seed=3)
        a = packers.pack_binary_gemv(t, method="lsb_first")
        b = packers.pack_binary_gemv(t, method="half2")
        assert not torch.equal(a, b), "lsb_first and half2 must produce different words"


class TestValidation:
    def test_rejects_non_int8(self, packers):
        with pytest.raises(TypeError):
            packers.pack_binary_gemv(torch.ones(2, 32, dtype=torch.float32))

    def test_rejects_bad_method(self, packers):
        with pytest.raises(ValueError):
            packers.pack_binary_gemv(torch.ones(2, 32, dtype=torch.int8), method="nope")
        with pytest.raises(ValueError):
            packers.unpack_binary_gemv(
                torch.zeros(2, 1, dtype=torch.int32), (2, 32), method="nope")

    def test_unpack_shape_check(self, packers):
        packed = torch.zeros(2, 1, dtype=torch.int32)
        with pytest.raises(ValueError):
            packers.unpack_binary_gemv(packed, (2, 64))  # expects 2 words per row


class TestMarlinPacker:
    """Structural contract of pack_binary_marlin(_fused)."""

    def test_fused_output_shapes_and_padding(self, packers):
        # N=256 (in), R=64 (rank, must pad to 256), M=512 (out)
        N, R, M = 256, 64, 512
        V = signs(R, N, seed=11)          # (rank, in) as NanoQuantLinear holds it
        U = signs(M, R, seed=12)          # (out, rank)
        scale_pre = torch.rand(N, dtype=torch.float16)
        scale_mid = torch.rand(R, dtype=torch.float16)
        scale_post = torch.rand(M, dtype=torch.float16)

        V_bits, U_bits, s_g, s_l, s_h, ws = packers.pack_binary_marlin_fused(
            V.T.contiguous(), U.T.contiguous(), scale_pre, scale_mid, scale_post
        )

        rank_p = 256
        # stage-1 weight packed from (R_p, N): shape (N//16, R_p//2)
        assert V_bits.shape == (N // 16, rank_p // 2)
        assert V_bits.dtype == torch.int32
        # stage-2 weight packed from (M, R_p): shape (R_p//16, M//2)
        assert U_bits.shape == (rank_p // 16, M // 2)
        assert U_bits.dtype == torch.int32
        assert s_g.numel() == N and s_l.numel() == rank_p and s_h.numel() == M
        assert s_l[R:].eq(0).all(), "padded scale_mid must be zero"
        assert ws.dtype == torch.int32
        assert ws.numel() >= max(R, M) // 128 * 32, "workspace too small"

    def test_packed_bits_device_follows_input(self, packers):
        N, R, M = 256, 256, 256
        V = signs(R, N, seed=13)
        U = signs(M, R, seed=14)
        out = packers.pack_binary_marlin_fused(
            V.T.contiguous(), U.T.contiguous(),
            torch.rand(N, dtype=torch.float16),
            torch.rand(R, dtype=torch.float16),
            torch.rand(M, dtype=torch.float16),
        )
        assert all(t.device.type == "cpu" for t in out)

    @pytest.mark.gpu
    def test_packer_device_parity(self, packers):
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        N, R, M = 256, 256, 256
        V = signs(R, N, seed=15)
        U = signs(M, R, seed=16)
        args = (V.T.contiguous(), U.T.contiguous(),
                torch.rand(N, dtype=torch.float16),
                torch.rand(R, dtype=torch.float16),
                torch.rand(M, dtype=torch.float16))
        cpu_out = packers.pack_binary_marlin_fused(*args)
        gpu_out = packers.pack_binary_marlin_fused(*[t.cuda() for t in args])
        for a, b in zip(cpu_out, gpu_out):
            assert torch.equal(a.cpu(), b.cpu()), "packer is device-dependent!"
