// CPUID probe + precise VCVTPH2PS semantics test
#include <cstdio>
#include <cstring>
#include <intrin.h>

int main() {
    int regs[4];
    // leaf 1: family/model/stepping + hypervisor bit
    __cpuid(regs, 1);
    int family = ((regs[0] >> 8) & 0xF) + (((regs[0] >> 20) & 0xFF) << 4);
    int model = ((regs[0] >> 4) & 0xF) | (((regs[0] >> 16) & 0xF) << 4);
    int stepping = regs[0] & 0xF;
    bool hypervisor = (regs[2] >> 31) & 1;
    printf("leaf1: family=%d model=%d stepping=%d hypervisor=%d\n",
           family, model, stepping, hypervisor);
    printf("  ECX(f16c bit29)=%d avx(bit28)=%d osxsave(bit27)=%d\n",
           (regs[2] >> 29) & 1, (regs[2] >> 28) & 1, (regs[2] >> 27) & 1);
    // leaf 7: AVX2 bit
    __cpuidex(regs, 7, 0);
    printf("leaf7: avx2(EBX bit5)=%d\n", (regs[1] >> 5) & 1);
    // hypervisor vendor
    if (hypervisor) {
        int hv[4];
        __cpuid(hv, 0x40000000);
        char name[13];
        memcpy(name, &hv[1], 12);
        name[12] = 0;
        printf("hypervisor vendor: '%s'\n", name);
    }
    // which source bytes does the ymm form convert?
    // 8 halves: lanes 0-3 = 1.0, lanes 4-7 = 2.0 (0x4000)
    unsigned short h[8] = {0x3c00, 0x3c00, 0x3c00, 0x3c00,
                           0x4000, 0x4000, 0x4000, 0x4000};
    __m128i raw = _mm_loadl_epi64((const __m128i*)h);
    // poison the untouched upper 64 bits of xmm with garbage
    raw = _mm_insert_epi16(raw, 0x7fff, 4);
    raw = _mm_insert_epi16(raw, 0x7fff, 5);
    raw = _mm_insert_epi16(raw, 0x7fff, 6);
    raw = _mm_insert_epi16(raw, 0x7fff, 7);
    float out[8];
    _mm256_storeu_ps(out, _mm256_cvtph_ps(raw));
    printf("ymm cvt out:");
    for (int i = 0; i < 8; i++) printf(" %g", out[i]);
    printf("\n");
    // 128-bit form for comparison
    float out4[4];
    _mm_storeu_ps(out4, _mm_cvtph_ps(raw));
    printf("xmm cvt out:");
    for (int i = 0; i < 4; i++) printf(" %g", out4[i]);
    printf("\n");
    return 0;
}
