# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Phase 6 — soak, fuzz, determinism and perf-smoke tests.

These run after phases 3-5 pass. Scale via env:
    NANOQUANT_SOAK_GEMV=1000   number of gemv fuzz cases   (default 500)
    NANOQUANT_SOAK_GEMM=300    number of gemm fuzz cases   (default 200)
    NANOQUANT_SOAK_REPEATS=200 determinism repeat count    (default 100)
"""

import hashlib
import os
import time

import pytest
import torch

import conftest as C
from helpers import kernel_access as K
from helpers import oracle

pytestmark = pytest.mark.phase6

SOAK_GEMV = int(os.environ.get("NANOQUANT_SOAK_GEMV", "500"))
SOAK_GEMM = int(os.environ.get("NANOQUANT_SOAK_GEMM", "200"))
SOAK_REPEATS = int(os.environ.get("NANOQUANT_SOAK_REPEATS", "100"))
REPORT_DIR = C.TESTS_AVX2_DIR / "reports"


class TestSoakGemv:
    @pytest.mark.soak
    @pytest.mark.slow
    def test_fuzz_soak(self, cpu_gemv_kernel, packers):
        g = torch.Generator().manual_seed(20260101)
        failures = []
        for i in range(SOAK_GEMV):
            N = int(torch.randint(1, 10, (1,), generator=g)) * 32
            R = int(torch.randint(1, 10, (1,), generator=g)) * 32
            M = int(torch.randint(1, 10, (1,), generator=g)) * 32
            seq = int(torch.randint(1, 5, (1,), generator=g))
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
            try:
                C.assert_close(y, ref.to(torch.float32), **C.tol_for(dtype, "oracle"),
                               msg=f"soak case {i} (N={N},R={R},M={M},seq={seq},{dtype})")
            except AssertionError as e:
                failures.append(str(e))
        assert not failures, f"{len(failures)}/{SOAK_GEMV} gemv soak cases failed:\n" + "\n".join(failures[:5])


class TestSoakGemm:
    @pytest.mark.soak
    @pytest.mark.slow
    def test_fuzz_soak(self, cpu_gemm_kernel, packers):
        g = torch.Generator().manual_seed(20260202)
        failures = []
        for i in range(SOAK_GEMM):
            N = int(torch.randint(1, 4, (1,), generator=g)) * 256
            R = int(torch.randint(1, 4, (1,), generator=g)) * 256
            M = int(torch.randint(1, 4, (1,), generator=g)) * 256
            batch = int(torch.randint(1, 70, (1,), generator=g))
            dtype = torch.float16 if i % 2 == 0 else torch.bfloat16
            case = oracle.make_gemm_case(N, R, M, batch, dtype=dtype, seed=i)
            packed = oracle.pack_gemm_case(case, packers)
            y = K.gemm_forward(packed["x"], packed["V_bits"], packed["U_bits"],
                               packed["s_g"], packed["s_l"], packed["s_h"],
                               packed["workspace"])
            ref = oracle.reference_forward(case["x"], case["scale_pre"], case["V"],
                                           case["scale_mid"], case["U"],
                                           case["scale_post"])
            y = C.clamp_for_path(y.to(torch.float32), path="gemm")
            try:
                C.assert_close(y, ref.to(torch.float32),
                               **C.tol_for(dtype, "oracle_gemm"),
                               msg=f"soak case {i} (N={N},R={R},M={M},batch={batch},{dtype})")
            except AssertionError as e:
                failures.append(str(e))
        assert not failures, f"{len(failures)}/{SOAK_GEMM} gemm soak cases failed:\n" + "\n".join(failures[:5])


class TestDeterminismSoak:
    @pytest.mark.soak
    @pytest.mark.slow
    def test_gemv_repeated_runs(self, cpu_gemv_kernel, packers):
        case = oracle.make_gemv_case(256, 128, 128, 2, dtype=torch.float16, seed=31)
        packed = oracle.pack_gemv_case(case, packers)
        args = (packed["x"], packed["scale_pre"], packed["V_bits"],
                packed["scale_mid"], packed["U_bits"], packed["scale_post"])
        base = K.gemv_forward(*args)
        h0 = hashlib.sha256(base.view(torch.uint8).numpy().tobytes()).hexdigest()
        for i in range(SOAK_REPEATS):
            y = K.gemv_forward(*args)
            h = hashlib.sha256(y.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            assert h == h0, f"gemv run {i} diverged"

    @pytest.mark.soak
    @pytest.mark.slow
    def test_gemm_repeated_runs(self, cpu_gemm_kernel, packers):
        case = oracle.make_gemm_case(256, 256, 256, 32, dtype=torch.float16, seed=32)
        packed = oracle.pack_gemm_case(case, packers)
        args = (packed["x"], packed["V_bits"], packed["U_bits"],
                packed["s_g"], packed["s_l"], packed["s_h"], packed["workspace"])
        base = K.gemm_forward(*args)
        h0 = hashlib.sha256(base.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        for i in range(SOAK_REPEATS):
            y = K.gemm_forward(*args)
            h = hashlib.sha256(y.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            assert h == h0, f"gemm run {i} diverged"


class TestPerfSmoke:
    """Records timing baselines (not a pass/fail gate). Writes a CSV report."""

    def _bench(self, fn, repeats=20, warmup=5):
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        times.sort()
        return times[len(times) // 2] * 1e3  # median, ms

    def test_record_baseline(self, cpu_gemv_kernel, cpu_gemm_kernel, packers):
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        rows = ["op,N,R,M,tokens,median_ms"]

        case = oracle.make_gemv_case(4096, 1024, 4096, 1, dtype=torch.float16, seed=51)
        packed = oracle.pack_gemv_case(case, packers)
        ms = self._bench(lambda: K.gemv_forward(
            packed["x"], packed["scale_pre"], packed["V_bits"],
            packed["scale_mid"], packed["U_bits"], packed["scale_post"]))
        rows.append(f"gemv,{case['N']},{case['R']},{case['M']},1,{ms:.4f}")

        case = oracle.make_gemm_case(4096, 1024, 4096, 128, dtype=torch.float16, seed=52)
        packed = oracle.pack_gemm_case(case, packers)
        ms = self._bench(lambda: K.gemm_forward(
            packed["x"], packed["V_bits"], packed["U_bits"],
            packed["s_g"], packed["s_l"], packed["s_h"], packed["workspace"]))
        rows.append(f"gemm,{case['N']},{case['R']},{case['M']},128,{ms:.4f}")

        out = REPORT_DIR / "perf_smoke.csv"
        out.write_text("\n".join(rows) + "\n")
        print(f"[perf] baseline written to {out}:\n" + "\n".join(rows[1:]))
