# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Phase 5 â€” end-to-end NanoQuantLinear integration on CPU.

Builds real NanoQuantLinear modules with synthetic (exact) binary factors and
checks the gemv/gemm kernel paths against the module's own reference path,
plus state-dict round-trip and the untouched training path.

Factor namespace orientation (mirrors admm_nq.factorize_admm_nanoquant):
    factors.B : (rank, in_features)   -> module.V  = binary_ste(B)
    factors.A : (rank, out_features)  -> module.U  = binary_ste(A.mT)
    scale_pre : (1, in_features); scale_post : (1, out_features)
    scale_mid : (1, rank) optional
"""

import argparse

import pytest
import torch
import torch.nn as nn

import conftest as C

pytestmark = pytest.mark.phase5


def _require_nanoquant():
    """Skip phase-5 tests when the nanoquant package (and its deps like
    transformers/loguru) is not installed in the environment."""
    try:
        import nanoquant  # noqa: F401
        from nanoquant.modules.linear import NanoQuantLinear  # noqa: F401
    except Exception as exc:
        pytest.skip(f"nanoquant package not importable: {exc}")
    from nanoquant.modules.linear import NanoQuantLinear  # noqa: F401
    return NanoQuantLinear


def _sign_matrix(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.where(
        torch.randint(0, 2, shape, generator=g) == 0,
        torch.full(shape, -1.0),
        torch.ones(shape),
    )


def _make_factor_namespace(out_features, in_features, rank, seed=0,
                           use_scale_mid=True):
    g = torch.Generator().manual_seed(seed)
    scale_pre = torch.rand((1, in_features), generator=g) * 0.2
    scale_post = torch.rand((1, out_features), generator=g) * 0.2
    ns = argparse.Namespace(
        scale_pre=scale_pre,
        scale_post=scale_post,
        B=_sign_matrix(rank, in_features, seed=seed + 1),   # (rank, in)
        A=_sign_matrix(rank, out_features, seed=seed + 2),  # (rank, out)
    )
    # training mode (__quant_convert__(do_train=True)) reads the latent
    # variants; supply the same +-1 matrices for both
    ns.B_latent = ns.B.clone()
    ns.A_latent = ns.A.clone()
    if use_scale_mid:
        ns.scale_mid = torch.rand((1, rank), generator=g) * 0.2
    return ns


def _build_quantized(kernel_type, out_features=256, in_features=256, rank=64,
                     seed=0, use_scale_mid=True):
    NanoQuantLinear = _require_nanoquant()

    linear = nn.Linear(in_features, out_features, bias=True)
    factors = _make_factor_namespace(out_features, in_features, rank,
                                     seed=seed, use_scale_mid=use_scale_mid)
    module = linear
    module.__class__ = NanoQuantLinear
    module.__quant_convert__(do_train=False, rank=rank, factor_results=factors)

    # capture reference-path output BEFORE _prepare_kernel deletes V/U
    # (the reference path does not cast x; production feeds module dtype)
    x = torch.randn((4, in_features)).to(module.dtype)
    with torch.no_grad():
        y_ref = module(x.clone())

    module._prepare_kernel(kernel_type=kernel_type, dtype=torch.float16)
    return module, x, y_ref


class TestGemvPath:
    def test_matches_reference(self, cpu_gemv_kernel):
        module, x, y_ref = _build_quantized("gemv", 256, 256, 64, seed=1,
                                            use_scale_mid=False)
        y = module(x.clone())
        C.assert_close(y.to(torch.float32), y_ref.to(torch.float32),
                       rtol=3e-2, atol=3e-2,
                       msg="gemv kernel path diverges from reference path")

    def test_gemv_with_scale_mid(self, cpu_gemv_kernel):
        module, x, y_ref = _build_quantized("gemv", 256, 256, 64, seed=2,
                                            use_scale_mid=True)
        y = module(x.clone())
        C.assert_close(y.to(torch.float32), y_ref.to(torch.float32),
                       rtol=3e-2, atol=3e-2,
                       msg="gemv kernel path (scale_mid) diverges")

    def test_3d_input_reshaped(self, cpu_gemv_kernel):
        module, x, y_ref = _build_quantized("gemv", 256, 256, 64, seed=3,
                                            use_scale_mid=False)
        x3 = x.view(2, 2, 256)
        y3 = module(x3.clone())
        assert y3.shape == (2, 2, 256)
        C.assert_close(y3.reshape(4, 256).to(torch.float32),
                       y_ref.to(torch.float32), rtol=3e-2, atol=3e-2,
                       msg="3-D input handling broken")

    def test_bias_added_exactly_once(self, cpu_gemv_kernel):
        module, _, _ = _build_quantized("gemv", 256, 256, 64, seed=4,
                                        use_scale_mid=False)
        y_zero = module(torch.zeros((1, 256)))
        C.assert_close(y_zero, module.bias.to(y_zero.dtype).reshape(1, -1),
                       rtol=1e-2, atol=1e-2,
                       msg="zero input must return exactly the bias")


class TestGemmPath:
    def test_matches_reference(self, cpu_gemm_kernel):
        module, x, y_ref = _build_quantized("gemm", 256, 256, 256, seed=5,
                                            use_scale_mid=True)
        y = module(x.clone())
        C.assert_close(y.to(torch.float32), y_ref.to(torch.float32),
                       rtol=3e-2, atol=3e-2,
                       msg="gemm kernel path diverges from reference path")

    def test_gemm_creates_unit_scale_mid(self, cpu_gemm_kernel):
        """Modules without scale_mid get a unit scale_mid for packing, which
        production then deletes (folded into the packed scales)."""
        module, _, _ = _build_quantized("gemm", 256, 256, 256, seed=6,
                                        use_scale_mid=False)
        # after _prepare_kernel the attribute is gone: folded into s2
        assert getattr(module, "scale_mid", None) is None
        x = torch.randn((4, 256)).to(module.dtype)
        with torch.no_grad():
            y = module(x.clone())
        assert torch.isfinite(y).all()


class TestGemliteRejectedOnCpu:
    def test_clear_error(self):
        NanoQuantLinear = _require_nanoquant()

        linear = nn.Linear(256, 256, bias=True)
        factors = _make_factor_namespace(256, 256, 64, seed=7,
                                         use_scale_mid=False)
        module = linear
        module.__class__ = NanoQuantLinear
        module.__quant_convert__(do_train=False, rank=64, factor_results=factors)
        with pytest.raises(Exception) as e:
            module._prepare_kernel(kernel_type="gemlite", dtype=torch.float16)
        assert "cuda" in str(e.value).lower(), \
            f"gemlite-on-CPU error must mention CUDA, got: {e.value}"


class TestTrainingPathUntouched:
    """do_train=True must keep autograd working through the STE reference."""

    def test_backward_and_loss_decrease(self):
        NanoQuantLinear = _require_nanoquant()

        linear = nn.Linear(128, 128, bias=True)
        factors = _make_factor_namespace(128, 128, 32, seed=8,
                                         use_scale_mid=True)
        module = linear
        module.__class__ = NanoQuantLinear
        module.__quant_convert__(do_train=True, rank=32, factor_results=factors)

        assert module.U_latent.requires_grad
        assert module.V_latent.requires_grad

        trainable = [p for p in module.parameters() if p.requires_grad]
        assert trainable, "no trainable params in training mode"
        opt = torch.optim.SGD(trainable, lr=1.0)
        x = torch.randn((8, 128)).to(module.dtype)
        target = torch.randn((8, 128)).to(module.dtype)

        first_loss = None
        last_loss = None
        for step in range(10):
            opt.zero_grad()
            y = module(x)
            loss = ((y - target) ** 2).mean()
            loss.backward()
            opt.step()
            if first_loss is None:
                first_loss = loss.item()
            last_loss = loss.item()
        assert last_loss < first_loss, (
            f"training path broken: loss {first_loss:.4f} -> {last_loss:.4f}"
        )


class TestStateDictRoundTrip:
    def test_save_load_bitwise(self, cpu_gemv_kernel, tmp_path):
        from nanoquant.modules.linear import NanoQuantLinear

        module, x, _ = _build_quantized("gemv", 256, 256, 64, seed=10,
                                        use_scale_mid=True)
        y1 = module(x.clone())
        sd_path = tmp_path / "module.pt"
        torch.save(module.state_dict(), sd_path)

        linear = nn.Linear(256, 256, bias=True)
        factors = _make_factor_namespace(256, 256, 64, seed=10,
                                         use_scale_mid=True)
        fresh = linear
        fresh.__class__ = NanoQuantLinear
        fresh.__quant_convert__(do_train=False, rank=64, factor_results=factors)
        # prep BEFORE load so squeezed scale shapes match the checkpoint
        fresh._prepare_kernel(kernel_type="gemv", dtype=torch.float16)

        state = torch.load(sd_path, weights_only=False)
        missing, unexpected = fresh.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected}"
        y2 = fresh(x.clone())
        C.assert_close(y2.to(torch.float32), y1.to(torch.float32),
                       rtol=1e-6, atol=1e-6, msg="state_dict round-trip diverged")
