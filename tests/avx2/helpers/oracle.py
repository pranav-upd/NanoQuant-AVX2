# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch reference implementations (the "oracle") used by every phase.

These are deliberately naive and device-agnostic. They reproduce the exact
math of the CUDA GEMV/Marlin kernels:

    stage 1:  interm[r] = scale_mid[r] * sum_k scale_pre[k] * sign(V[r,k]) * x[k]
    stage 2:  y[m]      = scale_post[m] * sum_r sign(U[m,r]) * interm[r]

which is identical to ``NanoQuantLinear._compute_forward`` with binary V/U:

    y = F.linear(F.linear(x * scale_pre, V) * scale_mid, U) * scale_post
"""

import argparse

import torch
import torch.nn.functional as F


def reference_forward(x, scale_pre, V, scale_mid, U, scale_post,
                      dtype=torch.float64, model_interm_quant=True):
    """Direct form of the two-stage binary factorized matmul (fp64 by default).

    x          : (..., N)
    scale_pre  : (N,)          (or (1, N))
    V          : (R, N)        signs in {-1, +1}
    scale_mid  : (R,) or None
    U          : (M, R)        signs in {-1, +1}
    scale_post : (M,)

    The kernels (CUDA and AVX2 alike) store the intermediate activation in
    x's dtype between the two stages; `model_interm_quant=True` rounds the
    intermediate to x's dtype so the reference matches that storage step.
    Algebra-equivalence tests pass False to compare pure forms.
    """
    xf = x.to(dtype)
    out = F.linear(xf * scale_pre.to(dtype), V.to(dtype))
    if scale_mid is not None:
        out = out * scale_mid.to(dtype)
    if model_interm_quant and x.dtype in (torch.float16, torch.bfloat16):
        # Model the kernel's numerics: stage 1 accumulates in fp32 (the
        # kernel's lane tree / CUDA's mma), then the intermediate is stored
        # in x's dtype. Computing the stage-1 sum in fp32 here aligns the
        # oracle's rounding boundaries with the kernel's.
        out32 = F.linear(x.to(torch.float32) * scale_pre.to(torch.float32),
                         V.to(torch.float32))
        if scale_mid is not None:
            out32 = out32 * scale_mid.to(torch.float32)
        out = out32.to(x.dtype).to(dtype)
    out = F.linear(out, U.to(dtype))
    return out * scale_post.to(dtype)


def hoisted_forward(x, scale_pre, V, scale_mid, U, scale_post,
                    dtype=torch.float64, model_interm_quant=True):
    """Hoisted form: precompute t = scale_pre * x once, then two sign matmuls.

    This is the algebra the AVX2 kernels implement (the per-row work never
    touches scale_pre). Phase 2 proves the two forms agree. The
    `model_interm_quant` flag exists for signature parity with
    reference_forward; this pure-algebra form never quantizes.
    """
    t = x.to(dtype) * scale_pre.to(dtype)
    # +-1 matmuls via signed accumulation
    interm = t @ V.to(dtype).T
    if scale_mid is not None:
        interm = interm * scale_mid.to(dtype)
    return (interm @ U.to(dtype).T) * scale_post.to(dtype)


def clamp_for_path(y: torch.Tensor, path: str) -> torch.Tensor:
    """Clamp final narrow exactly like the CUDA kernels do.

    GEMV path (gemv_kernel.cu): clamp_inf_for_half uses +/-64504.
    GEMM path (gemm_kernel.cu MarlinTraits): +/-65504 for fp16; bf16 needs no
    clamp (full fp32 exponent range).
    """
    if y.dtype == torch.float16:
        limit = 64504.0 if path == "gemv" else 65504.0
        return y.clamp(-limit, limit)
    return y


def make_gemv_case(N, R, M, seqlen, dtype=torch.float16, seed=0,
                   use_scale_mid=True, device="cpu"):
    """Build a full GEMV test case incl. packed bits in the CUDA 'half2' format.

    Shapes follow the CUDA kernel's constraints: N % 32 == 0 and R % 32 == 0
    (32-bit bit-packed words along both K dims). scale_mid may be None to
    exercise the optional-scale_l path.
    """
    assert N % 32 == 0 and R % 32 == 0, "test cases must satisfy kernel shape constraints"
    g = torch.Generator(device="cpu").manual_seed(seed)

    x = torch.randn((seqlen, N), generator=g, dtype=torch.float32).to(dtype)
    scale_pre = (torch.randn((N,), generator=g, dtype=torch.float32) * 0.25).to(dtype)
    scale_mid = (
        (torch.randn((R,), generator=g, dtype=torch.float32) * 0.25).to(dtype)
        if use_scale_mid else None
    )
    scale_post = (torch.randn((M,), generator=g, dtype=torch.float32) * 0.25).to(dtype)

    V = torch.where(
        torch.randint(0, 2, (R, N), generator=g) == 0,
        torch.full((R, N), -1, dtype=torch.int8),
        torch.ones((R, N), dtype=torch.int8),
    )
    U = torch.where(
        torch.randint(0, 2, (M, R), generator=g) == 0,
        torch.full((M, R), -1, dtype=torch.int8),
        torch.ones((M, R), dtype=torch.int8),
    )
    return dict(
        kind="gemv", N=N, R=R, M=M, seqlen=seqlen, dtype=dtype, seed=seed,
        x=x, scale_pre=scale_pre, scale_mid=scale_mid, scale_post=scale_post,
        V=V, U=U, device=device,
    )


def pack_gemv_case(case, packers, device="cpu"):
    """Pack a gemv case with the production packers ('half2' bit order)."""
    V_bits = packers.pack_binary_gemv(case["V"], method="half2")
    U_bits = packers.pack_binary_gemv(case["U"], method="half2")
    return dict(
        x=case["x"].to(device).contiguous(),
        scale_pre=case["scale_pre"].to(device).contiguous(),
        scale_mid=(case["scale_mid"].to(device).contiguous()
                   if case["scale_mid"] is not None else None),
        scale_post=case["scale_post"].to(device).contiguous(),
        V_bits=V_bits.to(device).contiguous(),
        U_bits=U_bits.to(device).contiguous(),
    )


def make_gemm_case(N, R, M, batch, dtype=torch.float16, seed=0, device="cpu"):
    """Build a GEMM (Marlin) test case. Constraints: N % 256 == 0,
    R % 256 == 0, M % 256 == 0 (Marlin packer + kernel tile requirements)."""
    assert N % 256 == 0 and R % 256 == 0 and M % 256 == 0, \
        "gemm cases must satisfy Marlin shape constraints"
    g = torch.Generator(device="cpu").manual_seed(seed)

    x = torch.randn((batch, N), generator=g, dtype=torch.float32).to(dtype)
    scale_pre = (torch.randn((N,), generator=g, dtype=torch.float32) * 0.25).to(dtype)
    scale_mid = (torch.randn((R,), generator=g, dtype=torch.float32) * 0.25).to(dtype)
    scale_post = (torch.randn((M,), generator=g, dtype=torch.float32) * 0.25).to(dtype)

    V = torch.where(
        torch.randint(0, 2, (R, N), generator=g) == 0,
        torch.full((R, N), -1, dtype=torch.int8),
        torch.ones((R, N), dtype=torch.int8),
    )
    U = torch.where(
        torch.randint(0, 2, (M, R), generator=g) == 0,
        torch.full((M, R), -1, dtype=torch.int8),
        torch.ones((M, R), dtype=torch.int8),
    )
    return dict(
        kind="gemm", N=N, R=R, M=M, batch=batch, dtype=dtype, seed=seed,
        x=x, scale_pre=scale_pre, scale_mid=scale_mid, scale_post=scale_post,
        V=V, U=U, device=device,
    )


def pack_gemm_case(case, packers, device="cpu"):
    """Pack via the fused Marlin packer (same tensors feed CUDA and CPU)."""
    V_bits, U_bits, s_g, s_l, s_h, workspace = packers.pack_binary_marlin_fused(
        case["V"].T.contiguous(),      # [N, R] as the fused packer expects
        case["U"].T.contiguous(),      # [R, M]
        case["scale_pre"],
        case["scale_mid"],
        case["scale_post"],
    )
    return dict(
        x=case["x"].to(device).contiguous(),
        V_bits=V_bits.to(device).contiguous(),
        U_bits=U_bits.to(device).contiguous(),
        s_g=s_g.to(device).contiguous(),
        s_l=s_l.to(device).contiguous(),
        s_h=s_h.to(device).contiguous(),
        workspace=workspace.to(device),
    )


def factor_namespace(scale_pre, V, U, scale_mid=None):
    """argparse.Namespace in the shape __quant_convert__ expects."""
    return argparse.Namespace(
        scale_pre=scale_pre,
        scale_post=None,  # set by caller
        V=V,
        U=U,
        scale_mid=scale_mid,
    )
