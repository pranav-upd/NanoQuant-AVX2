# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Thin wrappers around the binary_kernels dispatcher ops.

The CPU (AVX2) kernels register under the same op names as the CUDA kernels,
so these wrappers are backend-agnostic: they dispatch on the tensors' device.
"""

import os

import torch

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

SCALAR_ENV = "NANOQUANT_CPU_FORCE_SCALAR"


def gemv_forward(x, scale_pre, V_bits, scale_mid, U_bits, scale_post, cfg=None):
    """Decode-path op. Matches modules/linear.py's gemv call site."""
    cfg = {**GEMV_DEFAULT_CFG, **(cfg or {})}
    return torch.ops.binary_kernels.nanoquant_dyn_forward(
        x, scale_pre, V_bits, scale_mid, U_bits, scale_post, **cfg
    )


def gemm_forward(x, V_bits, U_bits, s_g, s_l, s_h, workspace):
    """Prefill-path op. Matches modules/linear.py's gemm call site."""
    return torch.ops.binary_kernels.marlin_nanoquant_forward(
        x, V_bits, U_bits, s_g, s_l, s_h, workspace
    )


def set_scalar_mode(enabled: bool) -> None:
    """Toggle the contract's per-call scalar fallback (Phase 3 differential)."""
    if enabled:
        os.environ[SCALAR_ENV] = "1"
    else:
        os.environ.pop(SCALAR_ENV, None)


def scalar_mode() -> bool:
    return os.environ.get(SCALAR_ENV) == "1"
