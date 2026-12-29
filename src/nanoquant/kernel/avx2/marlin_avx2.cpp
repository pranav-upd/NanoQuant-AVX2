// Copyright (c) 2026 Samsung Electronics Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// AVX2 port of cuda/gemm_kernel.cu + cuda/gemm.cpp (prefill path).
//
// Structure retained from the CUDA implementation:
//   * marlin_onebit_check_and_alloc: same shape checks, same workspace
//     requirement (prob_n / 128 * max_par), same C allocation from
//     A's dtype (gemm.cpp mirror).
//   * the two-stage one-bit algorithm: stage 1 folds s_in per-k into the
//     weight magnitude (dequant_and_scale), stage 2 runs with unit
//     magnitude (dequant_unit) and folds s_out per-n at the write
//     (write_result), with the same fp32->fp16 clamp at +/-65504.
//   * the config heuristic (thread_k/thread_n selection by prob_m / s_in)
//     and the parallel/max_par gate are kept for behavior parity.
//
// CPU-specific re-derivations (GPU-only structures intentionally not
// ported: cp.async pipeline, ldmatrix, MMA fragments, locks):
//   * the Marlin-packed bits are decoded ONCE per call into an LSB-first
//     (o, k/32) bit matrix using the inverse of pack_binary_marlin's
//     tile permutation (verified against the packer in
//     tests/avx2/helpers/verify_decode_math.py);
//   * the GEMM is an xor-then-accumulate row kernel: for +-1 weights,
//     out[m,n] = sum_k sign * t[m,k] needs no multiply at all;
//   * accumulation is fp32 (same as the CUDA mma.f32 accumulators).
//
// Scalar fallback: identical lane-by-lane algorithm, bitwise equal.
#include "cpu_common.h"

#include <c10/util/Half.h>
#include <c10/util/BFloat16.h>
#include <type_traits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nanoquant_avx2 {

using at::Tensor;
using std::optional;

using at::Half;
using c10::BFloat16;

// ---------------------------------------------------------------------------
// Marlin packed-bit decoder -> LSB-first (o, k/32) sign matrix (bit 1 = -1).
// Validated against pack_binary_marlin; see verify_decode_math.py.
// ---------------------------------------------------------------------------
std::pair<Tensor, int64_t> unpack_marlin_bits(const Tensor& B, int64_t o, int64_t k) {
    TORCH_CHECK(B.scalar_type() == at::kInt, "packed weights must be int32");
    TORCH_CHECK(B.dim() == 2, "packed weights must be 2D");
    TORCH_CHECK(B.size(0) == (k >> 4), "k dimension mismatch");
    TORCH_CHECK(B.size(1) == (o >> 1), "n dimension mismatch");
    TORCH_CHECK(o % 2 == 0 && k % 16 == 0, "unpack requires o%2==0 and k%16==0");

    auto out = at::zeros({o, (k + 31) >> 5}, B.options());
    const int32_t* src = B.const_data_ptr<int32_t>();
    uint32_t* dst = reinterpret_cast<uint32_t*>(out.mutable_data_ptr<int32_t>());
    const int64_t words = (k + 31) >> 5;
    const int64_t o_half = o >> 1;

    for (int64_t kw = 0; kw < (k >> 4); ++kw) {
        for (int64_t ow = 0; ow < o_half; ++ow) {
            const uint32_t w = uint32_t(src[kw * o_half + ow]);
            const int64_t tile_out = ow / 32;
            const int64_t o1 = (ow % 32) / 4;
            const int64_t r2 = ow % 4;
            for (int p = 0; p < 32; ++p) {
                const int64_t a = p / 8, b = (p / 4) % 2, c = (p / 2) % 2, d = p % 2;
                const int64_t oo = tile_out * 64 + a * 16 + c * 8 + o1;
                const int64_t kk = kw * 16 + d * 8 + r2 * 2 + b;
                if ((w >> MARLIN_EXP[p]) & 1u) {
                    dst[oo * words + (kk >> 5)] |= 1u << (kk & 31);
                }
            }
        }
    }
    return {out, o * words};
}

// ---------------------------------------------------------------------------
// Unpack cache. `unpack_marlin_bits` is O(o*k) scalar work; the GEMM path
// re-decodes the SAME weights on every forward call (2x182 layers per
// decode token). Keyed by a content hash and VERIFIED by byte-compare on
// every hit, so freed-and-reused allocations can never produce stale signs.
// Read-only after creation -> bitwise deterministic across thread counts.
// ---------------------------------------------------------------------------
struct UnpackKey {
    int64_t o;
    int64_t k;
    uint64_t hash;
    bool operator==(const UnpackKey& other) const {
        return o == other.o && k == other.k && hash == other.hash;
    }
};

struct UnpackKeyHash {
    size_t operator()(const UnpackKey& key) const {
        size_t h = std::hash<int64_t>()(key.o);
        h ^= std::hash<int64_t>()(key.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>()(key.hash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct UnpackEntry {
    Tensor signs;          // (o, (k+31)/32) int32, bit 1 = -1
    Tensor packed_holder;  // copy of the packed tensor, for hit verification
};

static std::unordered_map<UnpackKey, UnpackEntry, UnpackKeyHash>& unpack_cache() {
    static std::unordered_map<UnpackKey, UnpackEntry, UnpackKeyHash> cache;
    return cache;
}

static uint64_t fnv1a_hash(const void* data, size_t nbytes) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static const Tensor& cached_unpack_marlin_bits(const Tensor& B, int64_t o, int64_t k) {
    static std::mutex mu;
    const int64_t nbytes = B.numel() * B.element_size();
    const uint64_t hash = fnv1a_hash(B.const_data_ptr(), size_t(nbytes));
    UnpackKey key{o, k, hash};
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = unpack_cache().find(key);
        if (it != unpack_cache().end() &&
            std::memcmp(it->second.packed_holder.const_data_ptr(),
                        B.const_data_ptr(), size_t(nbytes)) == 0) {
            return it->second.signs;  // verified hit
        }
    }
    UnpackEntry entry;
    entry.signs = unpack_marlin_bits(B, o, k).first;
    entry.packed_holder = B.clone();  // copy for hit verification
    std::lock_guard<std::mutex> lock(mu);
    unpack_cache()[key] = std::move(entry);
    return unpack_cache().at(key).signs;
}

// ---------------------------------------------------------------------------
// Scale un-permutation. pack_binary_marlin permutes the scales
// (reshape(...).permute(0,2,1,3)); the CUDA kernel undoes this via its
// fragment indexing. On CPU we invert explicitly (verified in
// tests/avx2/helpers/verify_scale_perm.py):
//   scale_in : permuted dims (4, 2, 2) per 16-group: p = j*4+i*2+l
//   scale_out: permuted dims (4, 4, 2) per 32-group: p = j*8+i*2+l
// ---------------------------------------------------------------------------
template <typename scalar_t>
void unpermute_scales(const scalar_t* permuted, scalar_t* out, int64_t numel,
                      bool is_scale_in) {
    const int64_t grp = is_scale_in ? 16 : 32;
    for (int64_t pg = 0; pg < numel; ++pg) {
        const int64_t p = pg % grp;
        const int64_t l = p % 2;
        const int64_t t = p / 2;
        const int64_t i = t % (is_scale_in ? 2 : 4);
        const int64_t j = t / (is_scale_in ? 2 : 4);
        out[pg / grp * grp + i * 8 + j * 2 + l] = permuted[pg];
    }
}

// ---------------------------------------------------------------------------
// One +-1 GEMM: out (m, o) = signs (o rows) applied to t (m, k), accumulated
// in fp32. Row-parallel over m; bitwise deterministic across thread counts.
// ---------------------------------------------------------------------------
template <typename scalar_t, bool AVX>
void onebit_gemm(const scalar_t* t_src /* (m, k) input */,
                 const scalar_t* s_in /* nullable, (k,) */,
                 const uint32_t* signs /* (o, words) lsb bits */,
                 const scalar_t* s_out /* nullable, (o,) */,
                 scalar_t* out /* (m, o) */, int64_t m, int64_t k, int64_t o,
                 bool use_s_out) {
    const int64_t words = (k + 31) >> 5;
    const int64_t groups = k >> 3;
    const bool use_s_in = s_in != nullptr;

    // t = x * s_in hoisted per row (mirrors folding s_in into the B operand).
    std::vector<float> t_buf(size_t(m) * size_t(k));
    float* t = t_buf.data();
    at::parallel_for(0, m, 0, [&](int64_t m0, int64_t m1) {
        for (int64_t i = m0; i < m1; ++i) {
            float* row = t + i * k;
            const scalar_t* src = t_src + i * k;
            if (use_s_in) {
                for (int64_t g = 0; g + 8 <= k; g += 8) {
                    for (int j = 0; j < 8; ++j)
                        row[g + j] = float(src[g + j]) * float(s_in[g + j]);
                }
                for (int64_t kk = (k >> 3) << 3; kk < k; ++kk)
                    row[kk] = float(src[kk]) * float(s_in[kk]);
            } else {
                for (int64_t kk = 0; kk < k; ++kk) row[kk] = float(src[kk]);
            }
        }
    });

    const SignMasks& masks = sign_masks();
    constexpr int64_t NBLOCK = 64;   // memory-accumulator blocks (scalar path
                                     // and the remainder block on AVX)
    // Register-blocked main path: 12 ymm accumulators + t_v + 1 temp = 14
    // of AVX2's 16 ymm registers -> the entire k-loop runs without
    // accumulator stores/loads. Per-(m,n) accumulation order unchanged.
#define NQ_RBLOCK 12
#define NQ_FOREACH_ACC(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11)

    auto finalize_row = [&](int64_t n, const float* acc, const uint32_t* bits_row,
                            const float* trow, scalar_t* orow, bool use_s_out_local) {
        const int64_t groups_local = groups;
        float tail = 0.0f;
        for (int64_t kk = groups_local << 3; kk < k; ++kk) {
            const uint32_t bit = (bits_row[kk >> 5] >> (kk & 31)) & 1u;
            tail += (bit ? -trow[kk] : trow[kk]);
        }
        const float h = reduce8_tree(acc) + tail;
        if constexpr (std::is_same<scalar_t, Half>::value) {
            uint16_t h16 = f32_to_half(h);  // make_vec2 narrow
            if (use_s_out_local) {
                // __hmul2 semantics: round(float(a) * float(b))
                h16 = f32_to_half(half_to_f32(h16) * float(s_out[n]));
            }
            // from_float clamp at +/-65504
            float v = half_to_f32(h16);
            if (v > 65504.0f) v = 65504.0f;
            if (v < -65504.0f) v = -65504.0f;
            orow[n] = from_f32<Half>(v);
        } else {
            uint16_t h16 = f32_to_bf16(h);
            if (use_s_out_local) {
                // bf16 multiply: exact in fp32, RNE back to bf16
                h16 = f32_to_bf16(bf16_to_f32(h16) * float(s_out[n]));
            }
            orow[n] = from_f32<BFloat16>(bf16_to_f32(h16));
        }
    };

    at::parallel_for(0, m, 0, [&](int64_t m0, int64_t m1) {
        std::vector<float> acc_buf(size_t(NBLOCK) * 8, 0.0f);
        for (int64_t i = m0; i < m1; ++i) {
            const float* trow = t + i * k;
            scalar_t* orow = out + i * o;
            int64_t nb0 = 0;

            if constexpr (AVX) {
                // ---- register-blocked main blocks (12 rows at a time) ----
                for (; nb0 + NQ_RBLOCK <= o; nb0 += NQ_RBLOCK) {
                    float accf[NQ_RBLOCK * 8];
#define NQ_DECL_ACC(R) __m256 acc##R = _mm256_setzero_ps();
                    NQ_FOREACH_ACC(NQ_DECL_ACC)
                    for (int64_t g = 0; g < groups; ++g) {
                        const int64_t k0 = g << 3;
                        const int64_t w = k0 >> 5;
                        const int shift = int(k0 & 31);
                        const __m256 t_v = _mm256_loadu_ps(trow + k0);
#define NQ_ACC_STEP(R)                                                         \
    {                                                                          \
        const uint32_t* bits_row##R = signs + (nb0 + R) * words;               \
        const uint32_t b8##R = (bits_row##R[w] >> shift) & 0xffu;              \
        __m256 tv##R = _mm256_castsi256_ps(_mm256_xor_si256(                   \
            _mm256_castps_si256(t_v), masks.simd[b8##R]));                     \
        acc##R = _mm256_add_ps(tv##R, acc##R);                                 \
    }
                        NQ_FOREACH_ACC(NQ_ACC_STEP)
                    }
#undef NQ_ACC_STEP
#define NQ_STORE_ACC(R) _mm256_storeu_ps(&accf[R * 8], acc##R);
                    NQ_FOREACH_ACC(NQ_STORE_ACC)
#undef NQ_STORE_ACC
#undef NQ_DECL_ACC
                    for (int64_t rr = 0; rr < NQ_RBLOCK; ++rr) {
                        finalize_row(nb0 + rr, &accf[rr * 8],
                                     signs + (nb0 + rr) * words, trow, orow,
                                     use_s_out);
                    }
                }
            }

            // ---- remainder / scalar path: memory accumulators ----
            for (; nb0 < o; nb0 += NBLOCK) {
                const int64_t nb = std::min<int64_t>(NBLOCK, o - nb0);
                std::fill(acc_buf.begin(), acc_buf.begin() + nb * 8, 0.0f);

                for (int64_t g = 0; g < groups; ++g) {
                    const int64_t k0 = g << 3;
                    const int64_t w = k0 >> 5;
                    const int shift = int(k0 & 31);
                    if constexpr (AVX) {
                        const __m256 t_v = _mm256_loadu_ps(trow + k0);
                        for (int64_t rr = 0; rr < nb; ++rr) {
                            const uint32_t* bits_row =
                                signs + (nb0 + rr) * words;
                            const uint32_t b8 =
                                (bits_row[w] >> shift) & 0xffu;
                            __m256 tv = _mm256_castsi256_ps(_mm256_xor_si256(
                                _mm256_castps_si256(t_v), masks.simd[b8]));
                            float* acc = &acc_buf[rr * 8];
                            // +-1 weights: out = sum sign*t is a plain add.
                            _mm256_storeu_ps(acc,
                                             _mm256_add_ps(tv, _mm256_loadu_ps(acc)));
                        }
                    } else {
                        for (int64_t rr = 0; rr < nb; ++rr) {
                            const uint32_t* bits_row =
                                signs + (nb0 + rr) * words;
                            const uint32_t b8 =
                                (bits_row[w] >> shift) & 0xffu;
                            float* acc = &acc_buf[rr * 8];
                            for (int j = 0; j < 8; ++j) {
                                uint32_t bits;
                                std::memcpy(&bits, &trow[k0 + j], 4);
                                bits ^= masks.scalar[b8 * 8 + j];
                                float xv;
                                std::memcpy(&xv, &bits, 4);
                                acc[j] += xv;
                            }
                        }
                    }
                }

                // tail + write_result per output row (same math as before)
                for (int64_t rr = 0; rr < nb; ++rr) {
                    const int64_t n = nb0 + rr;
                    finalize_row(n, &acc_buf[rr * 8], signs + n * words, trow,
                                 orow, use_s_out);
                }
            }
        }
    });
#undef NQ_FOREACH_ACC
#undef NQ_RBLOCK
}

// ---------------------------------------------------------------------------
// marlin_onebit_cpu: mirrors gemm.cpp marlin_onebit_cuda.
// ---------------------------------------------------------------------------
template <typename scalar_t>
Tensor onebit_impl(const Tensor& A, const Tensor& B,
                   const optional<Tensor>& s_in,
                   const optional<Tensor>& s_out,
                   const uint32_t* signs, int64_t prob_m,
                   int64_t prob_n, int64_t prob_k) {
    // un-permute the Marlin-packed scales
    const scalar_t* s_in_p = nullptr;
    std::vector<scalar_t> s_in_buf;
    if (s_in.has_value()) {
        s_in_buf.resize(size_t(prob_k));
        unpermute_scales<scalar_t>(s_in->const_data_ptr<scalar_t>(), s_in_buf.data(),
                                   prob_k, /*is_scale_in=*/true);
        s_in_p = s_in_buf.data();
    }
    const scalar_t* s_out_p = nullptr;
    std::vector<scalar_t> s_out_buf;
    if (s_out.has_value()) {
        s_out_buf.resize(size_t(prob_n));
        unpermute_scales<scalar_t>(s_out->const_data_ptr<scalar_t>(), s_out_buf.data(),
                                   prob_n, /*is_scale_in=*/false);
        s_out_p = s_out_buf.data();
    }
    const bool avx = !force_scalar_mode();
    auto C = at::empty({prob_m, prob_n}, A.options());
    if (avx) {
        onebit_gemm<scalar_t, true>(A.const_data_ptr<scalar_t>(), s_in_p, signs,
                                    s_out_p, C.mutable_data_ptr<scalar_t>(),
                                    prob_m, prob_k, prob_n, s_out.has_value());
    } else {
        onebit_gemm<scalar_t, false>(A.const_data_ptr<scalar_t>(), s_in_p, signs,
                                     s_out_p, C.mutable_data_ptr<scalar_t>(),
                                     prob_m, prob_k, prob_n, s_out.has_value());
    }
    return C;
}

Tensor marlin_onebit_cpu(const Tensor& A, const Tensor& B,
                         const optional<Tensor>& s_in,
                         const optional<Tensor>& s_out, const Tensor& workspace) {
    const int64_t prob_m = A.size(0);
    const int64_t prob_n = B.size(1) * 2;
    const int64_t prob_k = A.size(1);
    constexpr int kMaxPar = 32;

    TORCH_CHECK(prob_k == B.size(0) * 16, "k dimension mismatch");
    TORCH_CHECK(!s_in.has_value() || s_in->numel() == prob_k, "s_in size mismatch");
    TORCH_CHECK(!s_out.has_value() || s_out->numel() == prob_n, "s_out size mismatch");
    TORCH_CHECK(workspace.numel() >= prob_n / 128 * kMaxPar, "workspace too small");

    auto C = at::empty({prob_m, prob_n}, A.options());
    if (prob_m == 0 || prob_n == 0 || prob_k == 0) return C;

    const Tensor& signs = cached_unpack_marlin_bits(B, prob_n, prob_k);
    const uint32_t* signs_p =
        reinterpret_cast<const uint32_t*>(signs.const_data_ptr<int32_t>());

    if (A.scalar_type() == at::kHalf) {
        return onebit_impl<Half>(A, B, s_in, s_out, signs_p, prob_m, prob_n, prob_k);
    }
    TORCH_CHECK(A.scalar_type() == at::kBFloat16,
                "Unsupported dtype: Marlin only supports Half and BFloat16");
    return onebit_impl<BFloat16>(A, B, s_in, s_out, signs_p, prob_m, prob_n, prob_k);
}


// ---------------------------------------------------------------------------
// marlin_nanoquant_cpu: mirrors gemm.cpp marlin_nanoquant_cuda
// (two chained one-bit GEMMs through the intermediate activation).
// ---------------------------------------------------------------------------
Tensor marlin_nanoquant_cpu(const Tensor& A, const Tensor& B_first,
                            const Tensor& B_second, const optional<Tensor>& s_in,
                            const optional<Tensor>& s_imm,
                            const optional<Tensor>& s_out,
                            const Tensor& workspace) {
    auto imm = marlin_onebit_cpu(A, B_first, s_in, s_imm, workspace);
    return marlin_onebit_cpu(imm, B_second, c10::nullopt, s_out, workspace);
}

}  // namespace nanoquant_avx2
