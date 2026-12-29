# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures and gates for the AVX2 CPU-kernel test suite.

CPU kernel contract (what the tests hold the implementation to)
---------------------------------------------------------------
The AVX2 kernels live in ``src/nanoquant/kernel/avx2/`` and register CPU
dispatch impls for the *same* TORCH_LIBRARY ops the CUDA kernels use:

  * ``binary_kernels::nanoquant_dyn_forward``  (decode / GEMV path)
  * ``binary_kernels::marlin_nanoquant_forward`` (prefill / GEMM path)

Hard contract points:

  1. The CPU kernels consume the *same* packed tensor formats as the CUDA
     kernels, so a packed weight produced by ``pack_binary_gemv`` (method
     "half2") or ``marlin_nanoquant_packer`` on CPU feeds both backends.
  2. ``NANOQUANT_CPU_FORCE_SCALAR=1`` (read via getenv at *call* time, not at
     import/registration time) forces the scalar reference path inside the
     extension. This is what makes the scalar-vs-SIMD bitwise differential
     test in phase 3 possible.
  3. Numerics mirror the CUDA kernels: fp16/bf16 arithmetic on the GEMV path
     (fp16/bf16 accumulator like ``__hfma2``), fp32 accumulation on the GEMM
     (Marlin) path, and clamping of the final narrow at +/-64504 on the GEMV
     path (``clamp_inf_for_half``) and +/-65504 on the GEMM path
     (``MarlinTraits::from_float``).
  4. The CUDA sources under ``src/nanoquant/kernel/cuda/`` are read-only for
     this port. Phase 0 enforces that with a sha256 manifest.

Run from the repo root:

    pytest tests/avx2 -m phase2          # one phase
    pytest tests/avx2                    # everything runnable now
"""

import sys
from pathlib import Path

import pytest
import torch

TESTS_AVX2_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_AVX2_DIR.parents[1]

# Make the src tree, the extension build dir and this test package importable.
_SRC = REPO_ROOT / "src"
_KERNEL_DIR = _SRC / "nanoquant" / "kernel"
for _p in (str(_SRC), str(_KERNEL_DIR), str(TESTS_AVX2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GEMV_OP = "nanoquant_dyn_forward"
GEMM_OP = "marlin_nanoquant_forward"

# Kernel-launch configuration matching production (modules/linear.py).
GEMV_DEFAULT_CFG = dict(
    num_thread_stage1=128,
    num_thread_stage2=128,
    num_row_per_warp_stage1=2,
    num_row_per_warp_stage2=2,
    num_acc_stage1=1,
    num_acc_stage2=1,
    num_pipeline_stage1=8,
    num_pipeline_stage2=8,
)

# ---------------------------------------------------------------------------
# Tolerances. fp16 storage quantizes at ~5e-4, bf16 at ~8e-3; kernel-side
# accumulation dtype differences (fp16 on the GEMV path, fp32 on the GEMM
# path) dominate the rest.
# ---------------------------------------------------------------------------
TOL = {
    "half": {
        # vs CUDA fp16 outputs: CUDA accumulates GEMV stage 1 in fp16 and
        # writes Marlin's split-K partials in fp16 — the CPU is strictly
        # more accurate, so the gold's own quantization sets the tolerance
        "golden": dict(rtol=4e-2, atol=4e-2),
        # the kernel's fp32-accumulated stage-1 sum can round to a different
        # fp16 interm than the fp64 oracle (1 ulp); atol covers those crossings
        "oracle": dict(rtol=5e-3, atol=8e-3),        # vs fp64 oracle, GEMV path
        # gemm: fp16 imm storage ulp crossings (order-of-accumulation effects
        # vs the fp64 oracle) dominate: observed worst ~0.026 at batch>=64
        "oracle_gemm": dict(rtol=8e-3, atol=6e-2),   # vs fp64 oracle, GEMM path
        # CUDA Marlin writes fp16 partials for batch>=64 (global_reduce)
        "golden_gemm": dict(rtol=2e-2, atol=2e-2),
        "xdev": dict(rtol=1e-2, atol=1e-2),          # GEMV vs GEMM cross-check
    },
    "bfloat16": {
        # CUDA's GEMV accumulates stage 1 IN bf16 (__hfma2) — coarser than the
        # CPU's fp32 accumulation — so CPU-vs-CUDA parity is loose by nature
        "golden": dict(rtol=8e-2, atol=8e-2),
        # bf16 interm quantization dominates at near-cancellation outputs;
        # both CUDA and AVX2 share it, the fp64 oracle does not
        "oracle": dict(rtol=5e-2, atol=5e-2),
        # bf16 imm ulp ~0.25 at |imm|~32 -> y errors of order 1e-1
        "oracle_gemm": dict(rtol=4e-2, atol=4e-1),
        "golden_gemm": dict(rtol=2e-2, atol=2e-2),
        "xdev": dict(rtol=3e-2, atol=3e-2),
    },
}


def tol_for(dtype: torch.dtype, kind: str) -> dict:
    key = "half" if dtype in (torch.float16, torch.float32) else "bfloat16"
    return dict(TOL[key][kind])


def clamp_for_path(y: torch.Tensor, path: str) -> torch.Tensor:
    """Delegate to the oracle's clamp helper (convenience for phase tests)."""
    from helpers.oracle import clamp_for_path as _clamp

    return _clamp(y, path)


# ---------------------------------------------------------------------------
# Extension / dispatch availability gates
# ---------------------------------------------------------------------------
def extension_import_error():
    """Return None if `binary_kernels` imports, else the error string."""
    try:
        import binary_kernels  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on build state
        return f"{type(exc).__name__}: {exc}"
    return None


def impl_registered(op_name: str, dispatch_key: str) -> bool:
    if extension_import_error() is not None:
        return False
    try:
        return torch._C._dispatch_has_kernel_for_dispatch_key(
            f"binary_kernels::{op_name}", dispatch_key
        )
    except (RuntimeError, AttributeError):
        return False


def cpu_gemv_available() -> bool:
    return impl_registered(GEMV_OP, "CPU")


def cpu_gemm_available() -> bool:
    return impl_registered(GEMM_OP, "CPU")


def cuda_available() -> bool:
    return impl_registered(GEMV_OP, "CUDA") and torch.cuda.is_available()


@pytest.fixture(scope="session")
def cpu_gemv_kernel():
    """Skip unless the AVX2 GEMV kernel has a CPU dispatch impl."""
    err = extension_import_error()
    if err is not None:
        pytest.skip(f"AVX2 extension not built yet (Phase 0 incomplete): {err}")
    if not cpu_gemv_available():
        pytest.skip("binary_kernels has no CPU impl for nanoquant_dyn_forward yet")
    yield


@pytest.fixture(scope="session")
def cpu_gemm_kernel():
    err = extension_import_error()
    if err is not None:
        pytest.skip(f"AVX2 extension not built yet (Phase 0 incomplete): {err}")
    if not cpu_gemm_available():
        pytest.skip("binary_kernels has no CPU impl for marlin_nanoquant_forward yet")
    yield


@pytest.fixture(scope="session")
def goldens_dir():
    d = TESTS_AVX2_DIR / "goldens"
    if not (d / "gemv_golden.pt").exists() and not (d / "gemm_golden.pt").exists():
        pytest.skip(
            "No cached goldens found. Generate them once on a GPU machine: "
            "docker compose run --rm gold python tests/avx2/goldens/generate.py"
        )
    return d


@pytest.fixture(scope="session")
def gemv_goldens(goldens_dir):
    path = goldens_dir / "gemv_golden.pt"
    if not path.exists():
        pytest.skip("gemv_golden.pt missing; regenerate goldens on a GPU machine")
    cases = torch.load(path, weights_only=False)
    assert isinstance(cases, list) and cases, "gemv golden file must be a non-empty list"
    return cases


@pytest.fixture(scope="session")
def gemm_goldens(goldens_dir):
    path = goldens_dir / "gemm_golden.pt"
    if not path.exists():
        pytest.skip("gemm_golden.pt missing; regenerate goldens on a GPU machine")
    cases = torch.load(path, weights_only=False)
    assert isinstance(cases, list) and cases, "gemm golden file must be a non-empty list"
    return cases


@pytest.fixture(scope="session")
def packers():
    try:
        from nanoquant.kernel import utils as u  # noqa: F401
    except Exception as exc:
        pytest.skip(f"nanoquant.kernel.utils not importable: {exc}")
    # The production packers are @torch.compile-decorated. Keep the test
    # suite compiler-independent by letting dynamo fall back to eager on
    # codegen problems (identical math, different code generation).
    try:
        import torch._dynamo as dynamo

        dynamo.config.suppress_errors = True
    except Exception:
        pass
    return u


# ---------------------------------------------------------------------------
# Assertion helpers used across phase files
# ---------------------------------------------------------------------------
def assert_close(actual: torch.Tensor, expected: torch.Tensor, *, rtol: float,
                 atol: float, msg: str = "") -> None:
    """isclose-based check that reports the real failing element (max |diff|
    among mismatches, not the worst-relative element)."""
    a = actual.detach().to(torch.float64)
    e = expected.detach().to(torch.float64)
    ok = torch.isclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
    if ok.all():
        return
    bad = ~ok
    n_bad = int(bad.sum())
    diff = (a - e).abs()
    masked = torch.where(bad, diff, torch.zeros_like(diff))
    i = int(masked.argmax())
    rel = diff / e.abs().clamp_min(1e-12)
    idx = torch.unravel_index(torch.tensor(i), a.shape)
    raise AssertionError(
        f"{msg}: {n_bad}/{a.numel()} elements mismatch "
        f"(worst failing at {tuple(int(v) for v in idx)}: "
        f"got {a.flatten()[i].item():.6g}, want {e.flatten()[i].item():.6g}, "
        f"abs {diff.flatten()[i].item():.3g}, rel {rel.flatten()[i].item():.3g}; "
        f"rtol={rtol}, atol={atol})")


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.numel() == 0:
        return True
    return torch.equal(a.view(torch.uint8).contiguous(), b.view(torch.uint8).contiguous())


# ---------------------------------------------------------------------------
# pytest markers
# ---------------------------------------------------------------------------
def pytest_configure(config):
    for marker in [
        "phase0: build, dispatch and CUDA-integrity gates",
        "phase1: packing contract tests",
        "phase2: pure-PyTorch algebra oracle tests",
        "phase3: AVX2 GEMV kernel tests",
        "phase4: AVX2 GEMM kernel tests",
        "phase5: end-to-end module integration tests",
        "phase6: soak / fuzz / perf-smoke tests",
        "gpu: requires a CUDA device",
        "slow: long-running stress tests",
    ]:
        config.addinivalue_line("markers", marker)
