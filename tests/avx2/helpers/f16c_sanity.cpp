// Standalone F16C sanity test (avx2 container)
#include <immintrin.h>
#include <cstdio>
#include <cstring>

int main() {
    unsigned short h[8] = {0x3c00, 0x3c00, 0x3c00, 0x3c00,
                           0x3c00, 0x3c00, 0x3c00, 0x3c00};
    __m128i raw = _mm_loadl_epi64((const __m128i*)h);
    float out[8];
    _mm256_storeu_ps(out, _mm256_cvtph_ps(raw));
    printf("cvtph2ps out:");
    for (int i = 0; i < 8; i++) printf(" %g", out[i]);
    printf("\n");

    float a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float b[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    __m256 acc_v = _mm256_loadu_ps(acc);
    acc_v = _mm256_fmadd_ps(_mm256_loadu_ps(b), _mm256_loadu_ps(a), acc_v);
    _mm256_storeu_ps(acc, acc_v);
    printf("fmadd acc:");
    for (int i = 0; i < 8; i++) printf(" %g", acc[i]);
    printf("\n");
    return 0;
}
