# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Phase 0 — build, dispatch routing and CUDA-source integrity gates."""

import hashlib
import sys
from pathlib import Path

import pytest
import torch

import conftest as C

pytestmark = pytest.mark.phase0

REPO_ROOT = C.REPO_ROOT
CUDA_DIR = REPO_ROOT / "src" / "nanoquant" / "kernel" / "cuda"
MANIFEST = C.TESTS_AVX2_DIR / "goldens" / "cuda_sources.sha256"


def _host_flags() -> set:
    """CPU ISA flags from /proc/cpuinfo (Linux/Docker)."""
    flags = set()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    break
    except OSError:
        pass
    return flags


class TestHostFeatures:
    def test_avx2_fma_f16c_present(self):
        if not Path("/proc/cpuinfo").exists():
            pytest.skip("host ISA check is Linux-only (Docker); on Windows run in the avx2 container")
        flags = _host_flags()
        missing = {"avx2", "fma", "f16c"} - flags
        assert not missing, f"host lacks required ISA flags: {missing}"

    def test_avx512_optional_reported(self):
        if not Path("/proc/cpuinfo").exists():
            pytest.skip("host ISA check is Linux-only (Docker); on Windows run in the avx2 container")
        flags = _host_flags()
        has = "avx512f" in flags
        print(f"[info] AVX-512F available: {has} (optional tier)")
        if not has:
            pytest.skip("AVX-512 not present on host (optional tier)")


class TestExtension:
    def test_extension_imports_or_skip(self):
        err = C.extension_import_error()
        if err is not None:
            pytest.skip(
                f"binary_kernels not built yet — build the AVX2 extension "
                f"(Phase 0 work) to pass this gate: {err}"
            )

    def test_cpu_impls_registered(self):
        if C.extension_import_error() is not None:
            pytest.skip("extension not built yet")
        missing = [
            f"binary_kernels::{op}" for op in (C.GEMV_OP, C.GEMM_OP)
            if not C.impl_registered(op, "CPU")
        ]
        assert not missing, f"missing CPU dispatch impls: {missing}"

    def test_cuda_impls_still_registered(self):
        """The port must never break the existing CUDA backend."""
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device in this environment (CPU-only build)")
        if C.extension_import_error() is not None:
            pytest.skip("extension not built yet")
        missing = [
            f"binary_kernels::{op}" for op in (C.GEMV_OP, C.GEMM_OP)
            if not C.impl_registered(op, "CUDA")
        ]
        assert not missing, f"CUDA impls vanished from the dispatcher: {missing}"

    def test_meta_impls_still_registered(self):
        if C.extension_import_error() is not None:
            pytest.skip("extension not built yet")
        missing = [
            f"binary_kernels::{op}" for op in (C.GEMV_OP, C.GEMM_OP)
            if not C.impl_registered(op, "Meta")
        ]
        assert not missing, f"Meta impls vanished from the dispatcher: {missing}"


class TestCudaSourcesUntouched:
    """sha256 manifest over src/nanoquant/kernel/cuda/ (created 2026-12-28)."""

    def test_cuda_sources_match_manifest(self):
        assert MANIFEST.exists(), (
            f"manifest missing: {MANIFEST}. Regenerate it only if you "
            "intentionally changed the CUDA kernels (which this port must not)."
        )
        expected = {}
        for line in MANIFEST.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            digest, relpath = line.split("  ", 1)
            expected[relpath] = digest.lower()

        actual = {}
        for f in sorted(CUDA_DIR.rglob("*")):
            if f.is_file():
                rel = f.relative_to(REPO_ROOT).as_posix()
                actual[rel] = hashlib.sha256(f.read_bytes()).hexdigest()

        assert set(actual) == set(expected), (
            f"CUDA source file set changed: "
            f"added={set(actual) - set(expected)} removed={set(expected) - set(actual)}"
        )
        changed = [p for p in expected if actual[p] != expected[p]]
        assert not changed, f"CUDA sources were modified: {changed}"
