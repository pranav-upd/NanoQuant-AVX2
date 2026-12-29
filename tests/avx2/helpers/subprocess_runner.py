# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Parent-side helpers for spawning controlled kernel subprocesses."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

RUNNER = Path(__file__).resolve().parent / "runners" / "run_kernel_case.py"


def run_kernel_subprocess(op: str, tensors: dict, *, env_overrides: dict = None,
                          cfg: dict = None, timeout: int = 600) -> torch.Tensor:
    """Execute one op call in a fresh python process and return its output."""
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.pop("NANOQUANT_CPU_FORCE_SCALAR", None)
    env.update(env_overrides or {})

    with tempfile.TemporaryDirectory() as tmp:
        case_path = os.path.join(tmp, "case.pt")
        out_path = os.path.join(tmp, "out.pt")
        torch.save({"tensors": {k: v.cpu() for k, v in tensors.items()},
                    "cfg": cfg or {}}, case_path)

        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--case", case_path,
             "--out", out_path, "--op", op],
            env=env, capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"subprocess kernel run failed (op={op}, env={env_overrides}):\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        y = torch.load(out_path, weights_only=False)
        with open(out_path + ".meta.json") as f:
            meta = json.load(f)
        digest = hashlib.sha256(
            y.contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        assert digest == meta["sha256"], "output file corrupted in transit"
        return y
