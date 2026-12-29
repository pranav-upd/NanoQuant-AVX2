# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Modal app: golden generation for the AVX2 port on an RTX PRO 6000.

Flow:
    1. CUDA 12.8 devel image + PyTorch (cu128) — sm_120 (Blackwell) capable.
    2. Repo `src/` and `tests/avx2/` are baked into the image.
    3. The (untouched) CUDA extension is compiled as an *image build layer*
       on the same GPU type, so cold starts don't rebuild it.
    4. `tests/avx2/goldens/generate.py` runs on the GPU; the produced .pt
       files are returned to the local driver and written into
       tests/avx2/goldens/ so every later AVX2 test run is GPU-free.

Run (the modal CLI lives in the Store Python 3.13):

    modal run docker/modal_gold.py

Notes:
  * RTX PRO 6000 (Blackwell) needs CUDA >= 12.8 and torch >= 2.7; both are
    pinned below.
  * If Modal renames the GPU slug, `modal run` will list valid slugs in its
    error message — adjust GPU below accordingly.
"""

import os
import subprocess
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
GPU = "RTX-PRO-6000"  # RTX PRO 6000 Blackwell (sm_120)

GOLDEN_FILES = ("gemv_golden.pt", "gemm_golden.pt", "manifest.json")
REMOTE_GOLDEN_DIR = "/repo/tests/avx2/goldens"


def _build_extension():
    """Image build layer: compile the untouched CUDA extension."""
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd="/repo/src/nanoquant/kernel",
        check=True,
    )
    print("[build] CUDA extension compiled")


image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential")
    # torch from the cu128 index (Blackwell/sm_120); pytest/numpy/ninja from PyPI.
    # Separate layers: --index-url would otherwise hide pytest from PyPI.
    .pip_install(
        "torch",
        extra_options="--index-url https://download.pytorch.org/whl/cu128",
    )
    .pip_install("pytest", "numpy", "ninja")
    # Force gcc/g++: torch refuses to build extensions with clang++ on Linux,
    # and without this the CUDA image's clang++ may be picked up instead.
    .env({
        "CC": "/usr/bin/gcc",
        "CXX": "/usr/bin/g++",
        "PYTHONPATH": "/repo/src:/repo/src/nanoquant/kernel",
    })
    .add_local_dir(REPO_ROOT / "src", "/repo/src", copy=True)
    .add_local_dir(REPO_ROOT / "tests" / "avx2", "/repo/tests/avx2", copy=True)
    .run_function(_build_extension, gpu=GPU, timeout=3600)
)

app = modal.App("nanoquant-gold", image=image)


def _make_image(extra_env=None):
    """Same CUDA image chain with optional extra env (e.g. PTX arch override)."""
    img = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
        .apt_install("build-essential")
        .pip_install(
            "torch",
            extra_options="--index-url https://download.pytorch.org/whl/cu128",
        )
        .pip_install("pytest", "numpy", "ninja")
        .env({
            "CC": "/usr/bin/gcc",
            "CXX": "/usr/bin/g++",
            "PYTHONPATH": "/repo/src:/repo/src/nanoquant/kernel",
        })
        .add_local_dir(REPO_ROOT / "src", "/repo/src", copy=True)
        .add_local_dir(REPO_ROOT / "tests" / "avx2", "/repo/tests/avx2", copy=True)
    )
    if extra_env:
        img = img.env(extra_env)
    return img.run_function(_build_extension, gpu=GPU, timeout=3600)


# Alternate build: compile to compute_90 PTX only; the sm_120 driver JITs it
# at load time. If the fault disappears under this build, it is a ptxas
# sm_120 codegen bug, not a kernel bug.
image_ptx = _make_image({"TORCH_CUDA_ARCH_LIST": "9.0+PTX"})


# Goldens are generated from the PTX-JIT build: native sm_120 SASS from
# ptxas 12.8 miscompiles the thread_m_blocks>=2 instantiations (illegal
# instruction fault for batch>16), while the same compute_90 PTX JIT-compiled
# by the driver computes correctly for every config. See
# tests/avx2/reports/modal_debug_gemm_ptx.log for the proof.
@app.function(image=image_ptx, gpu=GPU, timeout=3600)
def generate_goldens() -> dict:
    import torch

    print(f"[remote] GPU: {torch.cuda.get_device_name(0)} "
          f"(compute capability {torch.cuda.get_device_capability(0)})")
    print(f"[remote] torch {torch.__version__}, cuda {torch.version.cuda}")

    proc = subprocess.run(
        [sys.executable, "tests/avx2/goldens/generate.py"],
        cwd="/repo",
        capture_output=True,
        text=True,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"golden generation failed (exit {proc.returncode}):\n{proc.stderr}"
        )

    goldens = {}
    for name in GOLDEN_FILES:
        path = Path(REMOTE_GOLDEN_DIR) / name
        if not path.exists():
            raise RuntimeError(f"generate.py did not produce {name}")
        goldens[name] = path.read_bytes()
    return goldens


@app.local_entrypoint()
def main():
    files = generate_goldens.remote()

    dest = REPO_ROOT / "tests" / "avx2" / "goldens"
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (dest / name).write_bytes(data)
        print(f"[local] wrote {dest / name} ({len(data) / 1e6:.2f} MB)")

    print("\nDone. The AVX2 suite can now run GPU-free:")
    print("  pytest tests/avx2 -m 'phase3 or phase4'")


SWEEP_BATCHES = [2, 8, 16, 17, 24, 32, 33, 64, 128, 257]


def _run_one(batch, sanitizer, extra_env=None):
    """One batch in one subprocess; CUDA context dies on fault, so no reuse."""
    env = {**os.environ, "CUDA_LAUNCH_BLOCKING": "1",
           "TORCH_SHOW_CPP_STACKTRACES": "1"}
    env.update(extra_env or {})
    cmd = [sys.executable, "tests/avx2/goldens/debug_gemm.py", "--batch", str(batch)]
    if sanitizer:
        cmd = ["compute-sanitizer", "--tool", "memcheck",
               "--error-exitcode", "3", "--target-processes", "all"] + cmd
    proc = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True,
                          timeout=600, env=env)
    return proc


@app.function(image=image, gpu=GPU, timeout=3600)
def debug_gemm(sanitizer: bool = False, batch: int = 0) -> str:
    """Fault map across batch sizes. A CUDA context cannot survive an
    illegal-instruction fault, so every batch runs in its own subprocess.

    With `--batch N`, runs that single case (optionally under
    compute-sanitizer) for the exact faulting instruction/report instead.
    """
    if batch:
        proc = _run_one(batch, sanitizer)
        return proc.stdout + "\n" + proc.stderr + f"\n[exit={proc.returncode}]"

    lines = [f"[env] sweep with CUDA_LAUNCH_BLOCKING=1 "
             f"(sanitizer={sanitizer})"]
    for b in SWEEP_BATCHES:
        proc = _run_one(b, sanitizer=False)
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-2:])
        status = "PASS" if proc.returncode == 0 else "FAIL"
        lines.append(f"{status} batch={b:4d} (exit={proc.returncode}): {tail}")
    report = "\n".join(lines)
    if sanitizer:
        first_fail = next((b for b in SWEEP_BATCHES if "FAIL" in
                           [l for l in report.splitlines()
                            if l.startswith("FAIL") and f"batch={b:4d}" in l]), None)
        if first_fail is not None:
            proc = _run_one(first_fail, sanitizer=True)
            report += ("\n\n=== compute-sanitizer on first failing batch "
                       f"{first_fail} ===\n"
                       + proc.stdout + "\n" + proc.stderr)
    return report


@app.local_entrypoint()
def debug(sanitizer: bool = False, batch: int = 0):
    out = debug_gemm.remote(sanitizer, batch)
    print(out)
    # keep a local copy for the bug report
    log = REPO_ROOT / "tests" / "avx2" / "reports" / "modal_debug_gemm.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(out)
    print(f"[local] log saved to {log}")


FAMILY_CASES = [(17, 256), (32, 256), (128, 256), (17, 8192)]


@app.function(image=image, gpu=GPU, timeout=3600)
def debug_family_impl() -> str:
    """Probe the OTHER Marlin config families via direct onebit calls
    (s_in=None). If (m_blocks,16,8)/(m_blocks,32,8) pass while the fused
    path fails, the fault is specific to the nanoquant fused configs."""
    lines = ["[family] probe (s_in=None direct onebit calls)"]
    for batch, out in FAMILY_CASES:
        proc = subprocess.run(
            [sys.executable, "tests/avx2/goldens/debug_family.py",
             "--batch", str(batch), "--out", str(out)],
            cwd="/repo", capture_output=True, text=True, timeout=600,
            env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1"})
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-2:])
        status = "PASS" if proc.returncode == 0 else "FAIL"
        lines.append(f"{status} batch={batch} out={out} (exit={proc.returncode}): {tail}")
    return "\n".join(lines)


@app.local_entrypoint()
def debug_family():
    print(debug_family_impl.remote())


@app.function(image=image_ptx, gpu=GPU, timeout=3600)
def debug_ptx_impl(sanitizer: bool = False, batch: int = 0) -> str:
    """Same sweep as `debug` but on the PTX-JIT build (compute_90 -> sm_120)."""
    import torch  # confirm JIT: compiled arch differs from device arch

    print(f"[ptx] torch arch list resolved; device cc={torch.cuda.get_device_capability(0)}")
    proc = subprocess.run(
        [sys.executable, "-c",
         "import torch; print(torch.cuda.get_device_capability(0))"],
        cwd="/repo", capture_output=True, text=True)
    print(proc.stdout.strip())

    if batch:
        p = _run_one(batch, sanitizer)
        return p.stdout + "\n" + p.stderr + f"\n[exit={p.returncode}]"
    lines = ["[ptx] sweep with CUDA_LAUNCH_BLOCKING=1 (compute_90 PTX -> sm_120 JIT)"]
    for b in SWEEP_BATCHES:
        proc = _run_one(b, sanitizer=False)
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-2:])
        status = "PASS" if proc.returncode == 0 else "FAIL"
        lines.append(f"{status} batch={b:4d} (exit={proc.returncode}): {tail}")
    return "\n".join(lines)


@app.local_entrypoint()
def debug_ptx(batch: int = 0):
    out = debug_ptx_impl.remote(batch)
    print(out)
    log = REPO_ROOT / "tests" / "avx2" / "reports" / "modal_debug_gemm_ptx.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(out)
    print(f"[local] log saved to {log}")
