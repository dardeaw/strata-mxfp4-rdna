// src/quant/x86/dot_mxfp4_vnni.cpp - MXFP4 x Q8_0 with AVX-VNNI / AVX-VNNI-INT8 (Intel hybrid CPUs, which have no AVX-512).
//
// The Avx2 contract's bits: the integer sum of each 4-byte group is the one maddubs + madd gives (|w| <= 12, so no saturation), and the float
// steps are avx2::dot_mxfp4_q8_0's in its order.  Q8_0 activations are in [-127, 127]; -128, which vpsignb would wrap, never occurs.
//   vnni   Alder Lake and later: vpsignb twice, vpdpbusd
//   int8   Arrow Lake (S) / Lunar Lake and later: one vpdpbssd, no sign step
// Weights in cache, one P-core of a Core Ultra 7 265K, GB/s of weights: AVX2 18.6; one row vnni 20.3, int8 23.5; four rows vnni 23.5, int8 29.4.
// Rows read once from DRAM are bound by the memory and gain 0 to 12%.
//
// The file is compiled for AVX2; only the functions below carry the VNNI targets, and the tables are empty on a CPU without them.
// STRATA_NO_MXFP4_VNNI (any value) keeps the AVX2 kernels.
#include <immintrin.h>

#include <cstdlib>
#include <cstring>

#include "tier_common.hpp"
#include "../registry.hpp"
#include "strata/quant/isa.hpp"

#if defined(__clang__)
#if __clang_major__ >= 12
#define STRATA_MX_VNNI 1
#endif
#if __clang_major__ >= 16 && !defined(__apple_build_version__)
#define STRATA_MX_INT8 1
#endif
#elif defined(__GNUC__)
#if __GNUC__ >= 11
#define STRATA_MX_VNNI 1
#endif
#if __GNUC__ >= 13
#define STRATA_MX_INT8 1
#endif
#elif defined(_MSC_VER) && _MSC_VER >= 1930
#define STRATA_MX_VNNI 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_MX_TARGET(x) __attribute__((target(x)))
#define STRATA_MX_INLINE inline __attribute__((always_inline))
#else
#define STRATA_MX_TARGET(x)
#define STRATA_MX_INLINE __forceinline
#endif

namespace strata::quant {
namespace avx2 {
void dot_mxfp4_q8_0(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy);   // dot_avx2.cpp
}
namespace {

#if defined(STRATA_MX_VNNI)

STRATA_MX_INLINE float mx_half(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

STRATA_MX_INLINE float mx_hsum(__m256 x) {   // hsum_float_8's order
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

STRATA_MX_INLINE __m256i mx_decode(const uint8_t* q, __m256i lut, __m256i low) {
    const __m128i b = _mm_loadu_si128((const __m128i*) q);
    const __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 4), 1);
    return _mm256_shuffle_epi8(lut, _mm256_and_si256(v, low));
}

STRATA_MX_TARGET("avx2,fma,f16c,avxvnni") STRATA_MX_INLINE __m256i mx_sum_vnni(__m256i w, __m256i y) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(w, w), _mm256_sign_epi8(y, w));
}
#if defined(STRATA_MX_INT8)
STRATA_MX_TARGET("avx2,fma,f16c,avxvnni,avxvnniint8") STRATA_MX_INLINE __m256i mx_sum_int8(__m256i w, __m256i y) {
    return _mm256_dpbssd_epi32(_mm256_setzero_si256(), w, y);
}
#endif

// ROWS rows against one activation: its blocks are loaded and their scales converted once
#define STRATA_MX_KERNEL(NAME, TARGET, SUM, ROWS)                                                                                          \
    STRATA_MX_TARGET(TARGET) void NAME(int nb, float* out, const uint8_t* w, size_t row_bytes, const block_q8_0* y) {                      \
        const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));                                    \
        const __m256i low = _mm256_set1_epi8(0x0f);                                                                                        \
        __m256 a[ROWS], b[ROWS];                                                                                                           \
        for (int r = 0; r < ROWS; ++r) a[r] = b[r] = _mm256_setzero_ps();                                                                  \
        for (int i = 0; i < nb; i += 2) {                                                                                                  \
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) y[i].qs), y1 = _mm256_loadu_si256((const __m256i*) y[i + 1].qs);        \
            const float d0 = mx_half(y[i].d), d1 = mx_half(y[i + 1].d);                                                                    \
            STRATA_MX_UNROLL for (int r = 0; r < ROWS; ++r) {                                                                              \
                const block_mxfp4* x = (const block_mxfp4*) (w + (size_t) r * row_bytes) + i;                                              \
                a[r] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * e8m0_to_fp32_half(x[0].e)),                                                     \
                                       _mm256_cvtepi32_ps(SUM(mx_decode(x[0].qs, lut, low), y0)), a[r]);                                   \
                b[r] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * e8m0_to_fp32_half(x[1].e)),                                                     \
                                       _mm256_cvtepi32_ps(SUM(mx_decode(x[1].qs, lut, low), y1)), b[r]);                                   \
            }                                                                                                                              \
        }                                                                                                                                  \
        for (int r = 0; r < ROWS; ++r) out[r] = mx_hsum(_mm256_add_ps(a[r], b[r]));                                                        \
    }
#if defined(__clang__)
#define STRATA_MX_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define STRATA_MX_UNROLL _Pragma("GCC unroll 4")
#else
#define STRATA_MX_UNROLL
#endif

// an odd block count (no expert has one) takes the AVX2 kernel, which has the scalar tail
#define STRATA_MX_ENTRIES(ISA, TARGET, SUM)                                                                                                \
    STRATA_MX_KERNEL(rows1_##ISA, TARGET, SUM, 1)                                                                                          \
    STRATA_MX_KERNEL(rows4_##ISA, TARGET, SUM, 4)                                                                                          \
    void dot_##ISA(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {                      \
        const int nb = n / QK_MXFP4;                                                                                                       \
        if (nb & 1) return avx2::dot_mxfp4_q8_0(n, s, vx, vy);                                                                             \
        rows1_##ISA(nb, s, (const uint8_t*) vx, 0, (const block_q8_0*) vy);                                                                \
    }                                                                                                                                      \
    void dot_##ISA##_x4(int n, float out[4], const void* STRATA_RESTRICT w, size_t row_bytes, const void* STRATA_RESTRICT vy) {            \
        const int nb = n / QK_MXFP4;                                                                                                       \
        if (nb & 1) {                                                                                                                      \
            for (int r = 0; r < 4; ++r) avx2::dot_mxfp4_q8_0(n, out + r, (const uint8_t*) w + (size_t) r * row_bytes, vy);                 \
            return;                                                                                                                        \
        }                                                                                                                                  \
        rows4_##ISA(nb, out, (const uint8_t*) w, row_bytes, (const block_q8_0*) vy);                                                       \
    }                                                                                                                                      \
    const DotKernel k1_##ISA[] = {{dot_##ISA, Type::MXFP4, Type::Q8_0, Arith::Avx2, Isa::Avx2, "avx2_mxfp4_q8_0_" #ISA}};                  \
    const DotX4Kernel k4_##ISA[] = {{dot_##ISA##_x4, Type::MXFP4, Type::Q8_0, Arith::Avx2, Isa::Avx2, "avx2_mxfp4_q8_0_x4_" #ISA}};

STRATA_MX_ENTRIES(vnni, "avx2,fma,f16c,avxvnni", mx_sum_vnni)
#if defined(STRATA_MX_INT8)
STRATA_MX_ENTRIES(int8, "avx2,fma,f16c,avxvnni,avxvnniint8", mx_sum_int8)
#endif

/// 0 = none, 1 = AVX-VNNI, 2 = AVX-VNNI-INT8
int level() noexcept {
    static const int v = [] {
        if (std::getenv("STRATA_NO_MXFP4_VNNI") != nullptr) return 0;
#if defined(STRATA_MX_INT8)
        if (caps().avx_vnni_int8) return 2;
#endif
        return caps().avx_vnni ? 1 : 0;
    }();
    return v;
}

#endif  // STRATA_MX_VNNI

}  // namespace

DotTable avxvnni_dot_table() noexcept {
#if defined(STRATA_MX_INT8)
    if (level() == 2) return {k1_int8, 1};
#endif
#if defined(STRATA_MX_VNNI)
    if (level() == 1) return {k1_vnni, 1};
#endif
    return {nullptr, 0};
}

DotX4Table avxvnni_dot_x4_table() noexcept {
#if defined(STRATA_MX_INT8)
    if (level() == 2) return {k4_int8, 1};
#endif
#if defined(STRATA_MX_VNNI)
    if (level() == 1) return {k4_vnni, 1};
#endif
    return {nullptr, 0};
}

}  // namespace strata::quant
