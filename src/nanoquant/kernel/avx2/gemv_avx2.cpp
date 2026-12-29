// Copyright (c) 2026 Samsung Electronics Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// AVX2 port of cuda/gemv_kernel.cu (decode path).
//
// Algorithm and structure retained 1:1 from the CUDA kernel:
//   stage 1: interm[r] = scale_mid[r] * sum_n scale_g[n] * sign(V[r,n]) * x[n]
//            (__hfma2 accumulate -> warp reduce -> scale_l)
//   stage 2: y[m] = clamp(scale_post[m] * sum_r sign(U[m,r]) * interm[r])
//            (__hadd2 accumulate -> warp reduce -> scale_h -> clamp)
//
// Replacements:
//   __hfma2 / __hadd2   -> _mm256_fmadd_ps / _mm256_add_ps (fp32 lanes;
//                          more accurate than the CUDA fp16 accumulator,
//                          which the test tolerances account for)
//   apply_sign (XOR)    -> XOR of per-lane sign-bit masks from a 256-entry LUT
//   warp shfl reduce    -> same fixed scalar reduction tree in both paths
//   register pipeline   -> the CUDA software pipeline exists to hide global
//                          load latency; on CPU the out-of-order engine does
//                          this, so load_to_reg/calc_main run sequentially
//                          over the same group sequence (structure kept,
//                          double-buffering dropped deliberately)
//   clamp_inf_for_half  -> same +/-64504 clamp on the stage-2 store
//
// The scalar fallback (NANOQUANT_CPU_FORCE_SCALAR=1) executes the identical
// algorithm lane-by-lane with the same rounding, so the SIMD and scalar
// outputs are bitwise equal (phase-3 differential contract).
#include "cpu_common.h"

#include <c10/util/Half.h>
#include <c10/util/BFloat16.h>
#include <algorithm>
#include <type_traits>
#include <vector>

namespace nanoquant_avx2 {

using at::Tensor;
using std::optional;

using at::Half;
using c10::BFloat16;

// Load 8 consecutive scalars as fp32. 8 halves = 16 bytes = full xmm load.
template <typename scalar_t, bool AVX>
inline void load8(const scalar_t* p, float out[8]) {
    if constexpr (AVX && std::is_same<scalar_t, Half>::value) {
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        _mm256_storeu_ps(out, _mm256_cvtph_ps(raw));
    } else {
        for (int j = 0; j < 8; ++j) out[j] = to_f32(p[j]);
    }
}

// Sign-flip 8 floats in place. b8: bit j = lane j (1 -> negate, mirroring the
// CUDA sign-bit XOR).
template <bool AVX>
inline void flip8(float* v, uint32_t b8) {
    const SignMasks& m = sign_masks();
    if constexpr (AVX) {
        __m256 vv = _mm256_loadu_ps(v);
        vv = _mm256_castsi256_ps(
            _mm256_xor_si256(_mm256_castps_si256(vv), m.simd[b8]));
        _mm256_storeu_ps(v, vv);
    } else {
        for (int j = 0; j < 8; ++j) {
            uint32_t bits;
            std::memcpy(&bits, &v[j], 4);
            bits ^= m.scalar[b8 * 8 + j];
            std::memcpy(&v[j], &bits, 4);
        }
    }
}

// Accumulate: acc += mul * v (stage 1), or acc += v (stage 2, mul == nullptr).
template <bool AVX>
inline void acc8(float* acc, const float* mul, const float* v) {
    if constexpr (AVX) {
        __m256 a = _mm256_loadu_ps(acc);
        if (mul != nullptr) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(mul), _mm256_loadu_ps(v), a);
        } else {
            a = _mm256_add_ps(_mm256_loadu_ps(v), a);
        }
        _mm256_storeu_ps(acc, a);
    } else {
        if (mul != nullptr) {
            for (int j = 0; j < 8; ++j) acc[j] = std::fma(mul[j], v[j], acc[j]);
        } else {
            for (int j = 0; j < 8; ++j) acc[j] += v[j];
        }
    }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Stage 1: one sequence of x (N elements) -> interm (R elements).
// Mirrors nanoquant_stage1_impl (per-row sign decode, reduce, scale_mid).
//
// Perf structure: ROW-BLOCKING + OPERAND HOISTING. The k-group loop is
// outermost within a contiguous row chunk; t = scale_g .* x is hoisted once
// per k-group and shared by all rows in flight, so each row contributes one
// word load + XOR + add instead of re-loading and re-converting x/scale_g.
// Each row's k-group accumulation order is unchanged.
// ---------------------------------------------------------------------------
template <typename scalar_t, bool AVX>
void nanoquant_stage1_impl(const scalar_t* x, const scalar_t* scale_g,
                           const int32_t* Ubits /* V, (R, wordsN) */,
                           const scalar_t* scale_mid /* nullable */,
                           scalar_t* interm, int64_t N, int64_t R) {
    const int64_t words = (N + 31) >> 5;
    const int64_t groups = N >> 3;
    constexpr int64_t ROW_BLOCK = 64;
    const SignMasks& masks = sign_masks();

    at::parallel_for(0, R, 0, [&](int64_t r0, int64_t r1) {
        std::vector<float> acc_buf(size_t(ROW_BLOCK) * 8, 0.0f);
        float t_buf[8];

        for (int64_t rb0 = r0; rb0 < r1; rb0 += ROW_BLOCK) {
            const int64_t rb = std::min<int64_t>(ROW_BLOCK, r1 - rb0);
            std::fill(acc_buf.begin(), acc_buf.begin() + rb * 8, 0.0f);

            for (int64_t g = 0; g < groups; ++g) {
                const int64_t n0 = g << 3;
                // hoist t = scale_g .* x for this k-group (shared by rows)
                {
                    float x8[8], g8[8];
                    load8<scalar_t, AVX>(x + n0, x8);
                    load8<scalar_t, AVX>(scale_g + n0, g8);
                    for (int j = 0; j < 8; ++j) t_buf[j] = g8[j] * x8[j];
                }
                const int j0 = int(n0 & 31);
                const int64_t w = n0 >> 5;
                if constexpr (AVX) {
                    const __m256 t_v = _mm256_loadu_ps(t_buf);
                    for (int64_t rr = 0; rr < rb; ++rr) {
                        const int32_t* bits_row = Ubits + (rb0 + rr) * words;
                        const uint32_t b8 = extract8_half2_simd(uint32_t(bits_row[w]), j0);
                        __m256 tv = _mm256_castsi256_ps(
                            _mm256_xor_si256(_mm256_castps_si256(t_v), masks.simd_pext[b8]));
                        float* acc = &acc_buf[rr * 8];
                        _mm256_storeu_ps(acc, _mm256_add_ps(tv, _mm256_loadu_ps(acc)));
                    }
                } else {
                    for (int64_t rr = 0; rr < rb; ++rr) {
                        const int32_t* bits_row = Ubits + (rb0 + rr) * words;
                        const uint32_t b8 = extract8_half2(uint32_t(bits_row[w]), j0);
                        float* acc = &acc_buf[rr * 8];
                        for (int j = 0; j < 8; ++j) {
                            uint32_t bits;
                            std::memcpy(&bits, &t_buf[j], 4);
                            bits ^= masks.scalar[b8 * 8 + j];
                            float xv;
                            std::memcpy(&xv, &bits, 4);
                            acc[j] += xv;
                        }
                    }
                }
            }

            // tail (N % 8) + finalize per row (same math as before)
            for (int64_t rr = 0; rr < rb; ++rr) {
                const int64_t r = rb0 + rr;
                const int32_t* bits_row = Ubits + r * words;
                float tail = 0.0f;
                for (int64_t n = groups << 3; n < N; ++n) {
                    const uint32_t bit =
                        (uint32_t(bits_row[n >> 5]) >> GEMV_HALF2_POS[n & 31]) & 1u;
                    const float xv = bit ? -to_f32(x[n]) : to_f32(x[n]);
                    tail = std::fma(to_f32(scale_g[n]), xv, tail);
                }
                const float h = reduce8_tree(&acc_buf[rr * 8]) + tail;
                scalar_t res = from_f32<scalar_t>(h);
                if (scale_mid != nullptr) {
                    // __hmul semantics: round(float(a) * float(b))
                    res = from_f32<scalar_t>(to_f32(res) * to_f32(scale_mid[r]));
                }
                interm[r] = res;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Stage 2: interm (R) -> y (M). Mirrors nanoquant_stage2_impl, with the same
// row-blocking + hoisting: the interm k-group is loaded once and shared by
// all rows in flight. Per-row arithmetic is unchanged (plain add).
// ---------------------------------------------------------------------------
template <typename scalar_t, bool AVX>
void nanoquant_stage2_impl(const scalar_t* interm,
                           const int32_t* Vbits /* U, (M, wordsR) */,
                           const scalar_t* scale_h, scalar_t* y,
                           int64_t R, int64_t M) {
    const int64_t words = (R + 31) >> 5;
    const int64_t groups = R >> 3;
    constexpr int64_t ROW_BLOCK = 64;
    const SignMasks& masks = sign_masks();

    at::parallel_for(0, M, 0, [&](int64_t m0, int64_t m1) {
        std::vector<float> acc_buf(size_t(ROW_BLOCK) * 8, 0.0f);
        float t_buf[8];

        for (int64_t mb0 = m0; mb0 < m1; mb0 += ROW_BLOCK) {
            const int64_t mb = std::min<int64_t>(ROW_BLOCK, m1 - mb0);
            std::fill(acc_buf.begin(), acc_buf.begin() + mb * 8, 0.0f);

            for (int64_t g = 0; g < groups; ++g) {
                const int64_t r0 = g << 3;
                load8<scalar_t, AVX>(interm + r0, t_buf);  // hoisted shared operand
                const int j0 = int(r0 & 31);
                const int64_t w = r0 >> 5;
                if constexpr (AVX) {
                    const __m256 t_v = _mm256_loadu_ps(t_buf);
                    for (int64_t rr = 0; rr < mb; ++rr) {
                        const int32_t* bits_row = Vbits + (mb0 + rr) * words;
                        const uint32_t b8 = extract8_half2_simd(uint32_t(bits_row[w]), j0);
                        __m256 tv = _mm256_castsi256_ps(
                            _mm256_xor_si256(_mm256_castps_si256(t_v), masks.simd_pext[b8]));
                        float* acc = &acc_buf[rr * 8];
                        _mm256_storeu_ps(acc, _mm256_add_ps(tv, _mm256_loadu_ps(acc)));
                    }
                } else {
                    for (int64_t rr = 0; rr < mb; ++rr) {
                        const int32_t* bits_row = Vbits + (mb0 + rr) * words;
                        const uint32_t b8 = extract8_half2(uint32_t(bits_row[w]), j0);
                        float* acc = &acc_buf[rr * 8];
                        for (int j = 0; j < 8; ++j) {
                            uint32_t bits;
                            std::memcpy(&bits, &t_buf[j], 4);
                            bits ^= masks.scalar[b8 * 8 + j];
                            float xv;
                            std::memcpy(&xv, &bits, 4);
                            acc[j] += xv;
                        }
                    }
                }
            }

            // tail (R % 8) + finalize per row (same math as before)
            for (int64_t rr = 0; rr < mb; ++rr) {
                const int64_t m = mb0 + rr;
                const int32_t* bits_row = Vbits + m * words;
                float tail = 0.0f;
                for (int64_t r = groups << 3; r < R; ++r) {
                    const uint32_t bit =
                        (uint32_t(bits_row[r >> 5]) >> GEMV_HALF2_POS[r & 31]) & 1u;
                    const float xv = bit ? -to_f32(interm[r]) : to_f32(interm[r]);
                    tail += xv;
                }
                const float h = reduce8_tree(&acc_buf[rr * 8]) + tail;
                scalar_t res = from_f32<scalar_t>(h);
                res = from_f32<scalar_t>(to_f32(res) * to_f32(scale_h[m]));  // __hmul
                if constexpr (std::is_same<scalar_t, Half>::value) {
                    // clamp_inf_for_half: clamp the fp32 value to +/-64504
                    float v = to_f32(res);
                    if (v > 64504.0f) v = 64504.0f;
                    if (v < -64504.0f) v = -64504.0f;
                    y[m] = from_f32<Half>(v);
                } else {
                    y[m] = res;
                }
            }
        }
    });
}

// Dispatch (mirrors the wrapper in gemv_kernel.cu / gemv.h). The config knobs
// (num_thread_*, num_row_per_warp_*, num_acc_*, num_pipeline_*) are accepted
// for schema parity; the CPU row-parallel schedule subsumes them.
// ---------------------------------------------------------------------------
Tensor nanoquant_dyn_forward_cpu(
    const Tensor& x, const Tensor& scale_g, const Tensor& Ubits,
    const optional<Tensor>& scale_l, const Tensor& Vbits, const Tensor& scale_h,
    int64_t num_thread_stage1, int64_t num_thread_stage2,
    int64_t num_row_per_warp_stage1, int64_t num_row_per_warp_stage2,
    int64_t num_acc_stage1, int64_t num_acc_stage2,
    int64_t num_pipeline_stage1, int64_t num_pipeline_stage2) {
    (void)num_thread_stage1; (void)num_thread_stage2;
    (void)num_row_per_warp_stage1; (void)num_row_per_warp_stage2;
    (void)num_acc_stage1; (void)num_acc_stage2;
    (void)num_pipeline_stage1; (void)num_pipeline_stage2;

    const bool is_half = x.scalar_type() == at::kHalf;
    const bool is_bf16 = x.scalar_type() == at::kBFloat16;
    TORCH_CHECK(is_half || is_bf16, "Support only Half or BFloat16");

    const int64_t seqlen = x.dim() == 1 ? 1 : x.size(0);
    const int64_t N = x.size(-1);
    const int64_t R = Ubits.size(0);
    const int64_t M = scale_h.numel();

    auto interm = at::empty({seqlen, R}, x.options());
    auto y = at::empty({seqlen, M}, x.options());

    const bool avx = !force_scalar_mode();
    const int64_t elem = x.element_size();

    for (int64_t s = 0; s < seqlen; ++s) {
        const char* x_ptr = reinterpret_cast<const char*>(x.const_data_ptr()) + s * N * elem;
        char* im_ptr = reinterpret_cast<char*>(interm.mutable_data_ptr()) + s * R * elem;
        char* y_ptr = reinterpret_cast<char*>(y.mutable_data_ptr()) + s * M * elem;

        if (is_half) {
            const Half* xv = reinterpret_cast<const Half*>(x_ptr);
            Half* imv = reinterpret_cast<Half*>(im_ptr);
            Half* yv = reinterpret_cast<Half*>(y_ptr);
            const Half* sgv = scale_g.const_data_ptr<Half>();
            const Half* shv = scale_h.const_data_ptr<Half>();
            const Half* slv =
                scale_l.has_value() ? scale_l->const_data_ptr<Half>() : nullptr;
            if (avx) {
                nanoquant_stage1_impl<Half, true>(xv, sgv, Ubits.const_data_ptr<int32_t>(),
                                                  slv, imv, N, R);
                nanoquant_stage2_impl<Half, true>(imv, Vbits.const_data_ptr<int32_t>(),
                                                  shv, yv, R, M);
            } else {
                nanoquant_stage1_impl<Half, false>(xv, sgv, Ubits.const_data_ptr<int32_t>(),
                                                   slv, imv, N, R);
                nanoquant_stage2_impl<Half, false>(imv, Vbits.const_data_ptr<int32_t>(),
                                                   shv, yv, R, M);
            }
        } else {
            const BFloat16* xv = reinterpret_cast<const BFloat16*>(x_ptr);
            BFloat16* imv = reinterpret_cast<BFloat16*>(im_ptr);
            BFloat16* yv = reinterpret_cast<BFloat16*>(y_ptr);
            const BFloat16* sgv = scale_g.const_data_ptr<BFloat16>();
            const BFloat16* shv = scale_h.const_data_ptr<BFloat16>();
            const BFloat16* slv =
                scale_l.has_value() ? scale_l->const_data_ptr<BFloat16>() : nullptr;
            if (avx) {
                nanoquant_stage1_impl<BFloat16, true>(xv, sgv, Ubits.const_data_ptr<int32_t>(),
                                                      slv, imv, N, R);
                nanoquant_stage2_impl<BFloat16, true>(imv, Vbits.const_data_ptr<int32_t>(),
                                                      shv, yv, R, M);
            } else {
                nanoquant_stage1_impl<BFloat16, false>(xv, sgv, Ubits.const_data_ptr<int32_t>(),
                                                       slv, imv, N, R);
                nanoquant_stage2_impl<BFloat16, false>(imv, Vbits.const_data_ptr<int32_t>(),
                                                       shv, yv, R, M);
            }
        }
    }

    if (x.dim() == 1) return y.squeeze(0);
    return y;
}

}  // namespace nanoquant_avx2
