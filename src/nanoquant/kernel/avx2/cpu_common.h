// Copyright (c) 2026 Samsung Electronics Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Shared runtime support for the AVX2 CPU kernels.
//
// Structure mirrors src/nanoquant/kernel/cuda/cuda_utils.cuh: dtype utilities,
// sign-flip helpers and reduction primitives, with the CUDA calls replaced by
// AVX2 intrinsics. The scalar fallback executes the *identical algorithm*
// lane-by-lane (same FMA order, same reduction tree) so the two paths are
// bitwise equal, as the phase-3 differential test requires.
#pragma once

#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <c10/util/Half.h>
#include <c10/util/BFloat16.h>
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>

namespace nanoquant_avx2 {

// ---------------------------------------------------------------------------
// Execution mode. The contract (see tests/avx2/conftest.py) requires the env
// var to be read at CALL time, not at load time.
// ---------------------------------------------------------------------------
inline bool force_scalar_mode() {
    const char* e = std::getenv("NANOQUANT_CPU_FORCE_SCALAR");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

// ---------------------------------------------------------------------------
// Sign-mask expansion: an 8-bit value (bit j = weight sign of lane j, 1 = -1)
// expands to per-lane float sign-bit masks (0x80000000). Both the SIMD LUT
// and the scalar table hold the same values, guaranteeing bitwise equality.
// ---------------------------------------------------------------------------
struct SignMasks {
    __m256i simd[256];        // indexed by lane-order byte (bit j = lane j)
    __m256i simd_pext[256];   // indexed by PEXT-order byte (ascending bits)
    uint32_t scalar[256 * 8];
};

inline SignMasks build_sign_masks() {
    SignMasks t;
    for (int i = 0; i < 256; ++i) {
        uint32_t lanes[8];
        for (int j = 0; j < 8; ++j) {
            lanes[j] = ((i >> j) & 1u) ? 0x80000000u : 0u;
            t.scalar[i * 8 + j] = lanes[j];
        }
        t.simd[i] = _mm256_setr_epi32(
            int32_t(lanes[0]), int32_t(lanes[1]), int32_t(lanes[2]), int32_t(lanes[3]),
            int32_t(lanes[4]), int32_t(lanes[5]), int32_t(lanes[6]), int32_t(lanes[7]));
    }
    // PEXT gathers the sign bits in ascending position order; the lane-order
    // byte is a fixed bit permutation of that: lane bit j = pext bit
    // PEXT_PERM[j] (universal for all four j0 groups).
    constexpr int PEXT_PERM[8] = {3, 7, 2, 6, 1, 5, 0, 4};
    for (int pb = 0; pb < 256; ++pb) {
        int lane_byte = 0;
        for (int j = 0; j < 8; ++j) {
            lane_byte |= ((pb >> PEXT_PERM[j]) & 1) << j;
        }
        t.simd_pext[pb] = t.simd[lane_byte];
    }
    return t;
}

inline const SignMasks& sign_masks() {
    static const SignMasks t = build_sign_masks();
    return t;
}

// GEMV 'half2' bit positions inside a 32-bit word, chunk-local j = 0..31.
// L[2m] = 15-m, L[2m+1] = 31-m (verified against pack_binary_gemv).
inline constexpr int GEMV_HALF2_POS[32] = {
    15, 31, 14, 30, 13, 29, 12, 28,
    11, 27, 10, 26,  9, 25,  8, 24,
     7, 23,  6, 22,  5, 21,  4, 20,
     3, 19,  2, 18,  1, 17,  0, 16,
};

// Extract the 8 sign bits covering lanes [j0, j0+8) of one word as a byte
// (bit j of the byte = lane j). Groups of 8 are always inside one word.
// BMI2 path: one PEXT with a precomputed position mask per j0 (j0 in {0,8,16,24}).
#if defined(__BMI2__) || (defined(_MSC_VER) && defined(__AVX2__))
inline constexpr uint32_t GEMV_HALF2_MASK[4] = {
    (1u << 15) | (1u << 31) | (1u << 14) | (1u << 30) | (1u << 13) | (1u << 29) |
    (1u << 12) | (1u << 28),
    (1u << 11) | (1u << 27) | (1u << 10) | (1u << 26) | (1u << 9) | (1u << 25) |
    (1u << 8) | (1u << 24),
    (1u << 7) | (1u << 23) | (1u << 6) | (1u << 22) | (1u << 5) | (1u << 21) |
    (1u << 4) | (1u << 20),
    (1u << 3) | (1u << 19) | (1u << 2) | (1u << 18) | (1u << 1) | (1u << 17) |
    (1u << 0) | (1u << 16),
};

inline uint32_t extract8_half2_bmi2(uint32_t word, int j0_index) {
    return _pext_u32(word, GEMV_HALF2_MASK[j0_index & 3]);
}
#endif

inline uint32_t extract8_half2(uint32_t word, int j0) {
    uint32_t b = 0;
    for (int j = 0; j < 8; ++j) {
        b |= ((word >> GEMV_HALF2_POS[j0 + j]) & 1u) << j;
    }
    return b;
}

// Dispatch used by the SIMD paths: single-instruction gather when BMI2 is
// compiled in (all AVX2-era x86 has BMI2); the scalar fallback path keeps
// the portable bit loop and stays BMI2-free.
inline uint32_t extract8_half2_simd(uint32_t word, int j0) {
#if defined(__BMI2__)
    return _pext_u32(word, GEMV_HALF2_MASK[(j0 >> 3) & 3]);
#else
    return extract8_half2(word, j0);
#endif
}

// Marlin exponent table: packed bit p (p = 8a + 4b + 2c + d over
// o16, r1, o8, r8) lives at bit 15 - (2c + d) + 16b - 4a
// (verified against pack_binary_marlin via tests/avx2/helpers).
inline constexpr int MARLIN_EXP[32] = {
    15, 14, 13, 12, 31, 30, 29, 28,
    11, 10,  9,  8, 27, 26, 25, 24,
     7,  6,  5,  4, 23, 22, 21, 20,
     3,  2,  1,  0, 19, 18, 17, 16,
};

// ---------------------------------------------------------------------------
// Dtype conversion (mirrors the fp16/bf16 utilities in cuda_utils.cuh).
// Scalar fp16<->fp32 conversion via IEEE-754 bit manipulation, correctly
// rounded (RNE) in both directions — bitwise identical to the F16C hardware
// conversions, and identical between the SIMD and scalar paths (both use
// these helpers).
// ---------------------------------------------------------------------------
inline float half_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp16 = (h >> 10) & 0x1fu;
    const uint32_t man16 = h & 0x03ffu;
    uint32_t out;
    if (exp16 == 0) {
        if (man16 == 0) {
            out = sign;  // +-zero
        } else {
            // subnormal: normalize
            uint32_t m = man16;
            int e = 0;
            while (!(m & 0x0400u)) { m <<= 1; ++e; }
            m &= 0x03ffu;
            out = sign | (uint32_t(113 - e) << 23) | (m << 13);
        }
    } else if (exp16 == 0x1f) {
        out = sign | 0x7f800000u | (man16 << 13);  // inf / nan
    } else {
        out = sign | ((exp16 + 112u) << 23) | (man16 << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline uint16_t f32_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp_field = (x >> 23) & 0xffu;
    const uint32_t man = x & 0x007fffffu;
    if (exp_field == 0xffu) {
        if (man != 0) return uint16_t(sign | 0x7e00u | (man >> 13));  // nan
        return uint16_t(sign | 0x7c00u);                              // inf
    }
    const int32_t exp = int32_t(exp_field) - 127 + 15;
    if (exp >= 0x1f) return uint16_t(sign | 0x7c00u);  // overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);  // underflow -> +-zero
        // subnormal with round-to-nearest-even
        const uint32_t m = man | 0x00800000u;
        const uint32_t shift = uint32_t(14 - exp);
        uint32_t half_man = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_man & 1u))) ++half_man;
        return uint16_t(sign | half_man);
    }
    uint16_t h = uint16_t(sign | (uint32_t(exp) << 10) | (man >> 13));
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h = uint16_t(h + 1);
    return h;
}

// c10 dtype <-> float (software, correctly rounded; bitwise-equal to the
// F16C hardware conversions used on the SIMD path).
template <typename scalar_t>
inline float to_f32(scalar_t v) { return float(v); }
template <typename scalar_t>
inline scalar_t from_f32(float v) { return scalar_t(v); }

inline float bf16_to_f32(uint16_t b) {
    uint32_t x = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// Round-to-nearest-even fp32 -> bf16 (matches __float2bfloat16).
inline uint16_t f32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7fffu + lsb;
    return uint16_t(x >> 16);
}

// ---------------------------------------------------------------------------
// Reduction tree over the 8 accumulator lanes. Both paths run this exact
// scalar tree, so results are bitwise identical.
// ---------------------------------------------------------------------------
inline float reduce8_tree(const float* a) {
    float t0 = a[0] + a[1], t1 = a[2] + a[3];
    float t2 = a[4] + a[5], t3 = a[6] + a[7];
    float u0 = t0 + t1, u1 = t2 + t3;
    return u0 + u1;
}

// ---------------------------------------------------------------------------
// GEMV clamp semantics (gemv_kernel.cu: clamp_inf_for_half).
// ---------------------------------------------------------------------------
inline uint16_t clamp_store_half(float v) {
    if (v > 64504.0f) v = 64504.0f;
    if (v < -64504.0f) v = -64504.0f;
    return f32_to_half(v);
}

// Marlin narrow semantics (gemm_kernel.cu MarlinTraits::from_float):
// fp32 -> fp16 clamped to +/-65504; bf16 needs no clamp.
inline uint16_t marlin_store_half(float v) {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    return f32_to_half(v);
}

inline uint16_t marlin_store_bf16(float v) { return f32_to_bf16(v); }

}  // namespace nanoquant_avx2
