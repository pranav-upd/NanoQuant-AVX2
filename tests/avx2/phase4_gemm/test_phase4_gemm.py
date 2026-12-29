# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Phase 4 — AVX2 GEMM (Marlin prefill-path) kernel tests.

Requires the CPU dispatch impl of ``binary_kernels::marlin_nanoquant_forward``.
Numerics contract: fp32 accumulation (like the CUDA kernel's MMA accumulators),
final narrow clamped at +/-65504 for fp16.
"""

import os

import pytest
import torch

import conftest as C
from helpers import kernel_access as K
from helpers import oracle
from helpers import subprocess_runner as SP

pytestmark = pytest.mark.phase4

FUZZ_CASES = int(os.environ.get("NANOQUANT_FUZZ_CASES", "150"))


def _run(case, packed):
    return K.gemm_forward(
        packed["x"], packed["V_bits"], packed["U_bits"],
        packed["s_g"], packed["s_l"], packed["s_h"], packed["workspace"],
    )


class TestVsOracle:
    """Batch sweep incl. off-block sizes that exercise padding paths."""

    @pytest.mark.parametrize("batch", [1, 3, 8, 16, 17, 64, 65, 128, 257])
    def test_batch_sweep(self, cpu_gemm_kernel, packers, batch):
        N, R, M = 256, 256, 256
        case = oracle.make_gemm_case(N, R, M, batch, dtype=torch.float16,
                                     seed=batch)
        packed = oracle.pack_gemm_case(case, packers)
        y = _run(case, packed)
        ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                                       case["scale_mid"], case["U"], case["scale_post"])
        y = C.clamp_for_path(y.to(torch.float32), path="gemm")
        C.assert_close(y, ref.to(torch.float32),
                       **C.tol_for(torch.float16, "oracle_gemm"),
                       msg=f"gemm != oracle (batch={batch})")

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_dtype_sweep(self, cpu_gemm_kernel, packers, dtype):
        N, R, M, batch = 256, 256, 256, 32
        case = oracle.make_gemm_case(N, R, M, batch, dtype=dtype, seed=77)
        packed = oracle.pack_gemm_case(case, packers)
        y = _run(case, packed)
        ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                                       case["scale_mid"], case["U"], case["scale_post"])
        y = C.clamp_for_path(y.to(torch.float32), path="gemm")
        C.assert_close(y, ref.to(torch.float32),
                       **C.tol_for(dtype, "oracle_gemm"),
                       msg=f"gemm != oracle ({dtype})")

    @pytest.mark.slow
    def test_l2_overflow_stress(self, cpu_gemm_kernel, packers):
        """Shapes large enough that tiles spill cache layers."""
        N, R, M, batch = 1024, 512, 768, 64
        case = oracle.make_gemm_case(N, R, M, batch, dtype=torch.float16, seed=999)
        packed = oracle.pack_gemm_case(case, packers)
        y = _run(case, packed)
        ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                                       case["scale_mid"], case["U"], case["scale_post"])
        y = C.clamp_for_path(y.to(torch.float32), path="gemm")
        C.assert_close(y, ref.to(torch.float32),
                       **C.tol_for(torch.float16, "oracle_gemm"),
                       msg="gemm != oracle on cache-overflowing shape")


class TestGemmGemvAgreement:
    """The two kernels must compute the same function for small M."""

    @pytest.mark.parametrize("batch", [1, 2, 4, 8])
    def test_agreement(self, cpu_gemm_kernel, cpu_gemv_kernel, packers, batch):
        N, R, M = 256, 256, 256
        case = oracle.make_gemm_case(N, R, M, batch, dtype=torch.float16,
                                     seed=batch + 50)
        packed_g = oracle.pack_gemm_case(case, packers)
        y_gemm = _run(case, packed_g)

        # reuse the same signs/scales through the GEMV path (seqlen = batch)
        gemv_case = dict(
            kind="gemv", N=N, R=R, M=M, seqlen=batch, dtype=torch.float16,
            x=case["x"], scale_pre=case["scale_pre"], scale_mid=case["scale_mid"],
            scale_post=case["scale_post"], V=case["V"], U=case["U"],
        )
        packed_v = oracle.pack_gemv_case(gemv_case, packers)
        y_gemv = K.gemv_forward(packed_v["x"], packed_v["scale_pre"],
                                packed_v["V_bits"], packed_v["scale_mid"],
                                packed_v["U_bits"], packed_v["scale_post"])

        C.assert_close(y_gemm.to(torch.float32), y_gemv.to(torch.float32),
                       **C.tol_for(torch.float16, "xdev"),
                       msg=f"gemm and gemv disagree at batch={batch}")


class TestDeterminism:
    def test_repeated_runs_bitwise(self, cpu_gemm_kernel, packers):
        N, R, M, batch = 256, 256, 256, 16
        case = oracle.make_gemm_case(N, R, M, batch, dtype=torch.float16, seed=42)
        packed = oracle.pack_gemm_case(case, packers)
        base = _run(case, packed)
        for i in range(20):
            y = _run(case, packed)
            assert C.bitwise_equal(base, y), f"run {i} diverged bitwise"


class TestThreadInvariance:
    @pytest.mark.parametrize("batch", [16, 128])
    def test_bitwise_across_thread_counts(self, cpu_gemm_kernel, packers, batch):
        N, R, M = 256, 256, 256
        case = oracle.make_gemm_case(N, R, M, batch, dtype=torch.float16,
                                     seed=batch + 3)
        packed = oracle.pack_gemm_case(case, packers)
        tensors = {k: v for k, v in packed.items()}

        base = SP.run_kernel_subprocess("gemm", tensors, env_overrides={
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        for threads in ("2", "4", "0"):
            y = SP.run_kernel_subprocess("gemm", tensors, env_overrides={
                "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads})
            assert C.bitwise_equal(base, y), (
                f"thread count {threads} changed the gemm result bitwise"
            )


class TestShapeValidation:
    """The CPU op must keep the CUDA op's input checks."""

    def _bad_workspace(self, packers):
        N, R, M, batch = 256, 256, 256, 4
        case = oracle.make_gemm_case(N, R, M, batch, dtype=torch.float16, seed=8)
        packed = oracle.pack_gemm_case(case, packers)
        return case, packed

    def test_workspace_too_small_raises(self, cpu_gemm_kernel, packers):
        case, packed = self._bad_workspace(packers)
        tiny_ws = torch.zeros(1, dtype=torch.int32)
        with pytest.raises(Exception):
            K.gemm_forward(packed["x"], packed["V_bits"], packed["U_bits"],
                           packed["s_g"], packed["s_l"], packed["s_h"], tiny_ws)

    def test_k_dim_mismatch_raises(self, cpu_gemm_kernel, packers):
        N, R, M, batch = 256, 256, 256, 4
        case = oracle.make_gemm_case(N, R, M, batch, dtype=torch.float16, seed=9)
        packed = oracle.pack_gemm_case(case, packers)
        # feed x with the wrong K (512 instead of 256)
        x_bad = torch.randn((batch, 512), dtype=torch.float16)
        with pytest.raises(Exception):
            K.gemm_forward(x_bad, packed["V_bits"], packed["U_bits"],
                           packed["s_g"], packed["s_l"], packed["s_h"],
                           packed["workspace"])


class TestFuzz:
    @pytest.mark.slow
    def test_fuzz_vs_oracle(self, cpu_gemm_kernel, packers):
        g = torch.Generator().manual_seed(777)
        for i in range(FUZZ_CASES):
            N = int(torch.randint(1, 4, (1,), generator=g)) * 256
            R = int(torch.randint(1, 4, (1,), generator=g)) * 256
            M = int(torch.randint(1, 4, (1,), generator=g)) * 256
            batch = int(torch.randint(1, 70, (1,), generator=g))
            dtype = torch.float16 if i % 2 == 0 else torch.bfloat16
            case = oracle.make_gemm_case(N, R, M, batch, dtype=dtype, seed=i)
            packed = oracle.pack_gemm_case(case, packers)
            y = _run(case, packed)
            ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                                           case["scale_mid"], case["U"],
                                           case["scale_post"])
            y = C.clamp_for_path(y.to(torch.float32), path="gemm")
            C.assert_close(y, ref.to(torch.float32),
                           **C.tol_for(dtype, "oracle_gemm"),
                           msg=f"fuzz case {i} (N={N},R={R},M={M},batch={batch},{dtype})")


class TestGoldenParity:
    """Replay CUDA-Marlin-generated goldens through the CPU kernel."""

    def test_parity(self, cpu_gemm_kernel, gemm_goldens):
        for i, case in enumerate(gemm_goldens):
            tensors = {k: v.cpu().contiguous() for k, v in case["tensors"].items()}
            y = SP.run_kernel_subprocess("gemm", tensors)
            y_cuda = case["y_cuda"]
            C.assert_close(y.to(torch.float32), y_cuda.to(torch.float32),
                           **C.tol_for(y_cuda.dtype, "golden_gemm"),
                           msg=f"golden case {i} {case['meta']}")
