# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Phase 3 — AVX2 GEMV (decode-path) kernel tests.

Requires the CPU dispatch impl of ``binary_kernels::nanoquant_dyn_forward``
(see conftest for the contract). Tests skip cleanly until Phase 0 lands.
"""

import os

import pytest
import torch

import conftest as C
from helpers import kernel_access as K
from helpers import oracle
from helpers import subprocess_runner as SP

pytestmark = pytest.mark.phase3

FUZZ_CASES = int(os.environ.get("NANOQUANT_FUZZ_CASES", "300"))


# ---------------------------------------------------------------------------
# Deterministic spike tests: one-hot x + controlled sign bits make every
# output exactly predictable.
# ---------------------------------------------------------------------------
def _spike_setup(N, R, M, dtype):
    """x = one-hot at k0; all weights +1; scales constant 0.25."""
    k0 = N // 2
    x = torch.zeros((1, N), dtype=dtype)
    x[0, k0] = 1.0
    scale_pre = torch.full((N,), 0.25, dtype=dtype)
    scale_mid = torch.full((R,), 0.5, dtype=dtype)
    scale_post = torch.full((M,), 2.0, dtype=dtype)
    V = torch.ones((R, N), dtype=torch.int8)
    U = torch.ones((M, R), dtype=torch.int8)
    return k0, x, scale_pre, scale_mid, scale_post, V, U


class TestSpikes:
    def test_v_sign_flips_output_sign(self, cpu_gemv_kernel, packers):
        """y[m] = s_post[m] * sum_r U[m,r] * s_mid[r] * s_pre[k0] * V[r,k0]."""
        N, R, M = 32, 32, 32
        k0, x, s_pre, s_mid, s_post, V, U = _spike_setup(N, R, M, torch.float16)

        V[0, k0] = -1  # only rank-0 path is negative
        packed = oracle.pack_gemv_case(
            dict(kind="gemv", x=x, scale_pre=s_pre, scale_mid=s_mid,
                 scale_post=s_post, V=V, U=U), packers)
        y = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                           packed["scale_mid"], packed["U_bits"], packed["scale_post"])

        # expected: y[m] = 2 * 0.5 * sum_r U[m,r]*V[r,k0]*0.25
        expected = (2.0 * 0.5 * 0.25 * (U.float() @ V.float()[:, k0]))[None, :]
        C.assert_close(y, expected.to(y.dtype), rtol=1e-2, atol=1e-2,
                       msg="V-sign spike response wrong")

    def test_u_sign_flips_output_sign(self, cpu_gemv_kernel, packers):
        N, R, M = 32, 32, 32
        k0, x, s_pre, s_mid, s_post, V, U = _spike_setup(N, R, M, torch.float16)
        U[0, :] = -1  # row 0 negates the whole rank sum
        packed = oracle.pack_gemv_case(
            dict(kind="gemv", x=x, scale_pre=s_pre, scale_mid=s_mid,
                 scale_post=s_post, V=V, U=U), packers)
        y = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                           packed["scale_mid"], packed["U_bits"], packed["scale_post"])
        expected_pos = (2.0 * 0.5 * 0.25 * R)  # all-plus row value
        assert torch.allclose(y[0, 0], torch.tensor(-expected_pos, dtype=y.dtype),
                              rtol=1e-2), f"got {y[0, 0].item()}"
        assert torch.allclose(y[0, 1], torch.tensor(expected_pos, dtype=y.dtype),
                              rtol=1e-2), f"got {y[0, 1].item()}"

    def test_single_bit_response(self, cpu_gemv_kernel, packers):
        """Flipping one V sign changes y by exactly 2*s_pre[k0] (x one-hot)."""
        N, R, M = 32, 32, 32
        k0, x, s_pre, s_mid, s_post, V, U = _spike_setup(N, R, M, torch.float16)
        # normalize scales to 1 for an exact readout
        s_pre = torch.ones_like(s_pre)
        s_mid = torch.ones_like(s_mid)
        s_post = torch.ones_like(s_post)
        packed = oracle.pack_gemv_case(
            dict(kind="gemv", x=x, scale_pre=s_pre, scale_mid=s_mid,
                 scale_post=s_post, V=V, U=U), packers)
        y_plus = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                                packed["scale_mid"], packed["U_bits"],
                                packed["scale_post"])
        assert torch.allclose(y_plus, torch.full_like(y_plus, float(R)), atol=1e-2), \
            f"all-plus baseline wrong: {y_plus[0, :4].tolist()}"
        V[0, k0] = -1
        packed = oracle.pack_gemv_case(
            dict(kind="gemv", x=x, scale_pre=s_pre, scale_mid=s_mid,
                 scale_post=s_post, V=V, U=U), packers)
        y_flip = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                                packed["scale_mid"], packed["U_bits"],
                                packed["scale_post"])
        assert torch.allclose(y_flip, torch.full_like(y_flip, float(R) - 2.0),
                              atol=1e-2), \
            f"single-bit response wrong: {y_flip[0, :4].tolist()}"


class TestVsOracle:
    """Kernel vs fp64 oracle over a shape sweep."""

    @pytest.mark.parametrize("N,R,M,seq", [
        (32, 32, 32, 1), (64, 32, 64, 1), (128, 64, 128, 3),
        (256, 128, 128, 2), (32, 256, 32, 1), (512, 64, 512, 4),
    ])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("use_mid", [True, False])
    def test_shape_sweep(self, cpu_gemv_kernel, packers, N, R, M, seq, dtype, use_mid):
        case = oracle.make_gemv_case(N, R, M, seq, dtype=dtype,
                                     seed=N * 31 + R * 7 + seq, use_scale_mid=use_mid)
        packed = oracle.pack_gemv_case(case, packers)
        y = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                           packed["scale_mid"], packed["U_bits"], packed["scale_post"])
        ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                                       case["scale_mid"], case["U"], case["scale_post"])
        y = C.clamp_for_path(y.to(torch.float32), path="gemv")
        C.assert_close(y, ref.to(torch.float32),
                       **C.tol_for(dtype, "oracle"),
                       msg=f"kernel != oracle (N={N},R={R},M={M},seq={seq},{dtype})")

    def test_1d_input(self, cpu_gemv_kernel, packers):
        """x of dim 1 must be accepted and squeezed back (linear.py contract)."""
        case = oracle.make_gemv_case(64, 32, 64, 1, dtype=torch.float16, seed=5)
        packed = oracle.pack_gemv_case(case, packers)
        y2d = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                             packed["scale_mid"], packed["U_bits"], packed["scale_post"])
        y1d = K.gemv_forward(packed["x"][0].contiguous(), packed["scale_pre"],
                             packed["V_bits"], packed["scale_mid"],
                             packed["U_bits"], packed["scale_post"])
        assert y1d.dim() == 1, f"1-D input must yield 1-D output, got {y1d.shape}"
        assert C.bitwise_equal(y1d, y2d[0].contiguous()), "1-D path diverges from 2-D"


class TestScalarVsSimd:
    """Bitwise differential: scalar fallback path vs AVX2 path.

    Contract: NANOQUANT_CPU_FORCE_SCALAR is read per call via getenv.
    """

    @pytest.mark.parametrize("N,R,M,seq", [
        (32, 32, 32, 1), (128, 64, 128, 2), (256, 128, 64, 1),
    ])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_bitwise_identical(self, cpu_gemv_kernel, packers, N, R, M, seq, dtype):
        case = oracle.make_gemv_case(N, R, M, seq, dtype=dtype, seed=N + R + M + seq)
        packed = oracle.pack_gemv_case(case, packers)
        args = (packed["x"], packed["scale_pre"], packed["V_bits"],
                packed["scale_mid"], packed["U_bits"], packed["scale_post"])

        K.set_scalar_mode(False)
        y_simd = K.gemv_forward(*args)
        K.set_scalar_mode(True)
        try:
            y_scalar = K.gemv_forward(*args)
        finally:
            K.set_scalar_mode(False)

        assert C.bitwise_equal(y_simd, y_scalar), (
            "scalar and SIMD paths disagree bitwise "
            f"(N={N},R={R},M={M},seq={seq},{dtype})"
        )


class TestThreadInvariance:
    """Row-parallel design: output must be bitwise identical for any
    OMP_NUM_THREADS. Verified in fresh subprocesses."""

    @pytest.mark.parametrize("N,R,M,seq", [(64, 32, 64, 2), (256, 128, 128, 1)])
    def test_bitwise_across_thread_counts(self, cpu_gemv_kernel, packers, N, R, M, seq):
        case = oracle.make_gemv_case(N, R, M, seq, dtype=torch.float16,
                                     seed=N * 17 + R)
        packed = oracle.pack_gemv_case(case, packers)
        tensors = {k: v for k, v in packed.items()}
        if tensors["scale_mid"] is None:
            tensors.pop("scale_mid")

        base = SP.run_kernel_subprocess("gemv", tensors, env_overrides={
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        for threads in ("2", "4", "0"):  # 0 = OMP default
            y = SP.run_kernel_subprocess("gemv", tensors, env_overrides={
                "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads})
            assert C.bitwise_equal(base, y), (
                f"thread count {threads} changed the result bitwise"
            )


class TestClamping:
    """GEMV path clamps the final narrow at +/-64504 (clamp_inf_for_half)."""

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_fp16_clamp(self, cpu_gemv_kernel, packers, dtype):
        if dtype == torch.bfloat16:
            pytest.skip("clamp only applies to the fp16 narrow")
        N, R, M = 32, 32, 32
        _, x, s_pre, s_mid, s_post, V, U = _spike_setup(N, R, M, dtype)
        s_post = torch.full((M,), 32768.0, dtype=dtype)  # forces fp16 overflow -> inf -> clamp
        packed = oracle.pack_gemv_case(
            dict(kind="gemv", x=x, scale_pre=s_pre, scale_mid=s_mid,
                 scale_post=s_post, V=V, U=U), packers)
        y = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                           packed["scale_mid"], packed["U_bits"], packed["scale_post"])
        # 64504 is not representable in fp16 (ulp=32 there); the clamped float
        # rounds to 64512 — the same value CUDA's clamp_inf_for_half produces
        assert y.abs().max().item() <= 64512.0, \
            f"fp16 output not clamped: max |y| = {y.abs().max().item()}"
        assert torch.isfinite(y).all(), "fp16 output must not contain inf"

    def test_bf16_no_fp16_clamp(self, cpu_gemv_kernel, packers):
        """bf16 keeps the fp32 exponent range; huge values must survive."""
        N, R, M = 32, 32, 32
        _, x, s_pre, s_mid, s_post, V, U = _spike_setup(N, R, M, torch.bfloat16)
        s_post = torch.full((M,), 1e8, dtype=torch.bfloat16)
        packed = oracle.pack_gemv_case(
            dict(kind="gemv", x=x, scale_pre=s_pre, scale_mid=s_mid,
                 scale_post=s_post, V=V, U=U), packers)
        y = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                           packed["scale_mid"], packed["U_bits"], packed["scale_post"])
        assert y.abs().max().item() > 1e7, "bf16 output was wrongly clamped"


class TestFuzz:
    @pytest.mark.slow
    def test_fuzz_vs_oracle(self, cpu_gemv_kernel, packers):
        g = torch.Generator().manual_seed(1234)
        for i in range(FUZZ_CASES):
            N = int(torch.randint(1, 9, (1,), generator=g)) * 32
            R = int(torch.randint(1, 9, (1,), generator=g)) * 32
            M = int(torch.randint(1, 9, (1,), generator=g)) * 32
            seq = int(torch.randint(1, 4, (1,), generator=g))
            dtype = torch.float16 if i % 2 == 0 else torch.bfloat16
            use_mid = bool(int(torch.randint(0, 2, (1,), generator=g)))
            case = oracle.make_gemv_case(N, R, M, seq, dtype=dtype, seed=i,
                                         use_scale_mid=use_mid)
            packed = oracle.pack_gemv_case(case, packers)
            y = K.gemv_forward(packed["x"], packed["scale_pre"], packed["V_bits"],
                               packed["scale_mid"], packed["U_bits"],
                               packed["scale_post"])
            ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                                           case["scale_mid"], case["U"],
                                           case["scale_post"])
            y = C.clamp_for_path(y.to(torch.float32), path="gemv")
            C.assert_close(y, ref.to(torch.float32), **C.tol_for(dtype, "oracle"),
                           msg=f"fuzz case {i} (N={N},R={R},M={M},seq={seq},{dtype})")


class TestGoldenParity:
    """Replay CUDA-generated goldens through the CPU kernel."""

    def test_parity(self, cpu_gemv_kernel, gemv_goldens):
        for i, case in enumerate(gemv_goldens):
            tensors = {k: v.cpu().contiguous() for k, v in case["tensors"].items()
                       if v is not None}
            if tensors.get("scale_mid") is None:
                tensors.pop("scale_mid", None)
            y = SP.run_kernel_subprocess("gemv", tensors)  # subprocess: no GPU context needed
            y_cuda = case["y_cuda"]
            C.assert_close(y.to(torch.float32), y_cuda.to(torch.float32),
                           **C.tol_for(y_cuda.dtype, "golden"),
                           msg=f"golden case {i} {case['meta']}")
