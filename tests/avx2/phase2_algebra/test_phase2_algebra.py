# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 — pure-PyTorch algebra oracle tests (no kernel needed).

Proves the hoisted algebra the AVX2 kernels will implement is exactly
equivalent to the reference two-stage matmul, and to an fp64 shadow.
These tests gate the oracle itself; phases 3-6 reuse it.
"""

import pytest
import torch

import conftest as C
from helpers import oracle

pytestmark = pytest.mark.phase2


CASES = [
    (64, 32, 64, 1),
    (128, 64, 128, 3),
    (256, 128, 128, 2),
    (32, 256, 32, 1),
    (512, 64, 512, 4),
]


def _case(N, R, M, seq, seed, use_mid=True):
    return oracle.make_gemv_case(N, R, M, seq, dtype=torch.float32, seed=seed,
                                 use_scale_mid=use_mid)


class TestHoistedEquivalence:
    @pytest.mark.parametrize("N,R,M,seq", CASES)
    @pytest.mark.parametrize("use_mid", [True, False])
    def test_hoisted_equals_direct_fp64(self, N, R, M, seq, use_mid):
        c = _case(N, R, M, seq, seed=N * 7 + R, use_mid=use_mid)
        a = oracle.reference_forward(c["x"], c["scale_pre"], c["V"], c["scale_mid"],
                                     c["U"], c["scale_post"], dtype=torch.float64, model_interm_quant=False)
        b = oracle.hoisted_forward(c["x"], c["scale_pre"], c["V"], c["scale_mid"],
                                   c["U"], c["scale_post"], dtype=torch.float64, model_interm_quant=False)
        C.assert_close(b, a, rtol=1e-10, atol=1e-10,
                       msg=f"hoisted != direct (N={N},R={R},M={M},mid={use_mid})")

    @pytest.mark.parametrize("N,R,M,seq", CASES)
    def test_hoisted_equals_direct_fp32(self, N, R, M, seq):
        c = _case(N, R, M, seq, seed=N * 11 + M)
        a = oracle.reference_forward(c["x"], c["scale_pre"], c["V"], c["scale_mid"],
                                     c["U"], c["scale_post"], dtype=torch.float32, model_interm_quant=False)
        b = oracle.hoisted_forward(c["x"], c["scale_pre"], c["V"], c["scale_mid"],
                                   c["U"], c["scale_post"], dtype=torch.float32, model_interm_quant=False)
        C.assert_close(b, a, rtol=1e-5, atol=1e-5, msg=f"fp32 forms differ ({N},{R},{M})")


class TestAgainstFp64Shadow:
    """Direct form itself must track fp64 ground truth tightly in fp32."""

    @pytest.mark.parametrize("N,R,M,seq", CASES)
    def test_fp32_tracks_fp64(self, N, R, M, seq):
        c = _case(N, R, M, seq, seed=N * 3 + seq)
        y64 = oracle.reference_forward(c["x"], c["scale_pre"], c["V"], c["scale_mid"],
                                       c["U"], c["scale_post"], dtype=torch.float64, model_interm_quant=False)
        y32 = oracle.reference_forward(c["x"], c["scale_pre"], c["V"], c["scale_mid"],
                                       c["U"], c["scale_post"], dtype=torch.float32, model_interm_quant=False)
        C.assert_close(y32.to(torch.float64), y64, rtol=1e-4, atol=1e-4,
                       msg=f"fp32 oracle drifts from fp64 ({N},{R},{M})")


class TestSignSemantics:
    """The +-1 response: flipping one weight bit flips one scaled contribution."""

    def test_single_weight_response(self):
        N, R, M, seq = 32, 32, 32, 1
        c = _case(N, R, M, seq, seed=99)
        x = c["x"]
        # make x a one-hot so the math is exactly readable
        x.zero_()
        x[0, 7] = 1.0
        y_plus = oracle.reference_forward(x, c["scale_pre"], c["V"], c["scale_mid"],
                                          c["U"], c["scale_post"], dtype=torch.float64, model_interm_quant=False)
        V_flip = c["V"].clone()
        V_flip[0, 7] = -1 if V_flip[0, 7] == 1 else 1
        y_flip = oracle.reference_forward(x, c["scale_pre"], V_flip, c["scale_mid"],
                                          c["U"], c["scale_post"], dtype=torch.float64, model_interm_quant=False)
        expected_delta = (c["scale_pre"][7].to(torch.float64)
                          * (V_flip[0, 7].to(torch.float64) - c["V"][0, 7].to(torch.float64))
                          * c["scale_mid"][0].to(torch.float64)
                          * c["U"][0, 0].to(torch.float64)
                          * c["scale_post"][0].to(torch.float64))
        delta = y_flip[0, 0] - y_plus[0, 0]
        assert torch.isclose(delta, expected_delta, rtol=1e-9), \
            f"sign-flip response wrong: {delta.item()} vs {expected_delta.item()}"

    def test_plus_minus_one_magnitude(self):
        # with x = all ones and all weights +1, y[r] = s_mid[r] * sum(s_pre) etc.
        N, R, M = 32, 32, 32
        g = torch.Generator().manual_seed(5)
        x = torch.ones((1, N))
        s_pre = torch.randn(N, generator=g, dtype=torch.float64)
        s_mid = torch.randn(R, generator=g, dtype=torch.float64)
        s_post = torch.randn(M, generator=g, dtype=torch.float64)
        V = torch.ones((R, N))
        U = torch.ones((M, R))
        y = oracle.reference_forward(x, s_pre, V, s_mid, U, s_post, dtype=torch.float64, model_interm_quant=False)
        expected = s_post * ((s_mid * s_pre.sum()) @ U.to(torch.float64).T)
        C.assert_close(y, expected.reshape(1, M), rtol=1e-12, atol=1e-12)


class TestSpecialValues:
    def test_nan_propagation(self):
        N, R, M = 32, 32, 32
        c = _case(N, R, M, 1, seed=1)
        x = c["x"].clone()
        x[0, 0] = float("nan")
        y = oracle.reference_forward(x, c["scale_pre"], c["V"], c["scale_mid"],
                                     c["U"], c["scale_post"], dtype=torch.float32, model_interm_quant=False)
        assert torch.isnan(y).all(), "NaN in x must propagate to all outputs"

    def test_inf_propagation(self):
        N, R, M = 32, 32, 32
        c = _case(N, R, M, 1, seed=2)
        x = c["x"].clone()
        x[0, :] = float("inf")
        y = oracle.reference_forward(x, c["scale_pre"], c["V"], c["scale_mid"],
                                     c["U"], c["scale_post"], dtype=torch.float32, model_interm_quant=False)
        # +/-inf contributions cancel to NaN inside the reduction; either way
        # the non-finite input must never produce finite output.
        assert (torch.isinf(y) | torch.isnan(y)).all(), \
            "Inf in x must not produce finite outputs"


class TestBatchSemantics:
    """Each sequence row is independent (kernel grid.y = seqlen)."""

    @pytest.mark.parametrize("seq", [1, 2, 5, 9])
    def test_rows_independent(self, seq):
        N, R, M = 64, 64, 64
        c = _case(N, R, M, seq, seed=seq)
        y = oracle.reference_forward(c["x"], c["scale_pre"], c["V"], c["scale_mid"],
                                     c["U"], c["scale_post"], dtype=torch.float64, model_interm_quant=False)
        for s in range(seq):
            y1 = oracle.reference_forward(c["x"][s:s + 1], c["scale_pre"], c["V"],
                                          c["scale_mid"], c["U"], c["scale_post"],
                                          dtype=torch.float64, model_interm_quant=False)
            C.assert_close(y[s:s + 1], y1, rtol=1e-12, atol=1e-12,
                           msg=f"row {s} not independent")
