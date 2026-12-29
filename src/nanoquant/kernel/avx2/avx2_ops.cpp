// Copyright (c) 2026 Samsung Electronics Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Op registration for the AVX2 CPU kernels.
//
// Registers CPU (+Meta, for CPU-only builds) impls under the SAME
// `binary_kernels` namespace the CUDA extension uses, so tensors on any
// device dispatch to the right backend. Op definitions are guarded: if the
// CUDA extension was imported first (and defined the ops), the defs are
// skipped and only the CPU impls are added. Import order in a CUDA+AVX2
// environment must therefore be: CUDA module first, this one second.
#include <torch/extension.h>

#include "cpu_common.h"

namespace nanoquant_avx2 {

using at::Tensor;
using std::optional;

Tensor nanoquant_dyn_forward_cpu(
    const Tensor& x, const Tensor& scale_g, const Tensor& Ubits,
    const optional<Tensor>& scale_l, const Tensor& Vbits, const Tensor& scale_h,
    int64_t num_thread_stage1, int64_t num_thread_stage2,
    int64_t num_row_per_warp_stage1, int64_t num_row_per_warp_stage2,
    int64_t num_acc_stage1, int64_t num_acc_stage2,
    int64_t num_pipeline_stage1, int64_t num_pipeline_stage2);

Tensor marlin_onebit_cpu(const Tensor& A, const Tensor& B,
                         const optional<Tensor>& s_in,
                         const optional<Tensor>& s_out, const Tensor& workspace);

Tensor marlin_nanoquant_cpu(const Tensor& A, const Tensor& B_first,
                            const Tensor& B_second, const optional<Tensor>& s_in,
                            const optional<Tensor>& s_imm,
                            const optional<Tensor>& s_out,
                            const Tensor& workspace);

// --- Meta implementations (shape-only; mirror pybind.cpp) ------------------
Tensor nanoquant_meta_cpu(
    const Tensor& x, const Tensor& scale_g, const Tensor& Ubits,
    const optional<Tensor>& scale_l, const Tensor& Vbits, const Tensor& scale_h,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {
    const int64_t M = scale_h.numel();
    auto output_shape = x.sizes().vec();
    output_shape.back() = M;
    return at::empty(output_shape, x.options());
}

Tensor marlin_onebit_meta_cpu(const Tensor& A, const Tensor& B,
                              const optional<Tensor>&, const optional<Tensor>&,
                              const Tensor&) {
    const int64_t prob_n = B.size(1) * 2;
    auto output_shape = A.sizes().vec();
    output_shape.back() = prob_n;
    return at::empty(output_shape, A.options());
}

Tensor marlin_nanoquant_meta_cpu(const Tensor& A, const Tensor&,
                                 const Tensor& B_second, const optional<Tensor>&,
                                 const optional<Tensor>&, const optional<Tensor>&,
                                 const Tensor&) {
    // final output width = out_features of the second stage; the fused
    // wrapper's C is allocated by the first call's shape contract, so mirror
    // the CUDA meta: output shape = A's shape with last dim = prob_n of the
    // SECOND weight matrix, which the caller knows; here we reuse the CUDA
    // convention (first-stage prob_n via B_first) — the CUDA meta uses
    // scale_h-derived M; B_second's rows encode it as size(0).
    auto output_shape = A.sizes().vec();
    output_shape.back() = B_second.size(1) * 2;
    return at::empty(output_shape, A.options());
}

}  // namespace nanoquant_avx2

namespace na = nanoquant_avx2;

TORCH_LIBRARY(binary_kernels, m) {
    try {
        m.def(
            "nanoquant_dyn_forward("
            "Tensor x, Tensor scale_g, Tensor Ubits, Tensor? scale_l, Tensor Vbits, Tensor scale_h, "
            "int num_thread_stage1=128, int num_thread_stage2=128, int num_row_per_warp_stage1=2, "
            "int num_row_per_warp_stage2=2, int num_acc_stage1=4, int num_acc_stage2=4, "
            "int num_pipeline_stage1=2, int num_pipeline_stage2=2) -> Tensor");
        m.def(
            "marlin_onebit_forward("
            "Tensor x, Tensor weight, Tensor? scale_g, Tensor? scale_h, "
            "Tensor(a!) workspace) -> Tensor");
        m.def(
            "marlin_nanoquant_forward("
            "Tensor x, Tensor weight_u, Tensor weight_v, "
            "Tensor? scale_g, Tensor? scale_l, Tensor? scale_h, "
            "Tensor(a!) workspace) -> Tensor");
    } catch (const c10::Error&) {
        // Ops already defined by the CUDA extension; only add impls below.
    }
}

TORCH_LIBRARY_IMPL(binary_kernels, CPU, m) {
    m.impl("nanoquant_dyn_forward", &na::nanoquant_dyn_forward_cpu);
    m.impl("marlin_onebit_forward", &na::marlin_onebit_cpu);
    m.impl("marlin_nanoquant_forward", &na::marlin_nanoquant_cpu);
}

TORCH_LIBRARY_IMPL(binary_kernels, Meta, m) {
    // Guarded: the CUDA extension may have registered Meta already.
    try {
        m.impl("nanoquant_dyn_forward", &na::nanoquant_meta_cpu);
        m.impl("marlin_onebit_forward", &na::marlin_onebit_meta_cpu);
        m.impl("marlin_nanoquant_forward", &na::marlin_nanoquant_meta_cpu);
    } catch (const c10::Error&) {
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "NanoQuant AVX2 CPU kernels";
}
