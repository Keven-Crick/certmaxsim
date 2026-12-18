#include "certmaxsim.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

static inline float next_up_f32(float x) {
    return std::nextafter(x, std::numeric_limits<float>::infinity());
}

static inline double canon_zero_f64(double x) {
    return (x == 0.0) ? 0.0 : x;
}

extern "C" const char* certmaxsim_isa_name(void) {
#if defined(__AVX2__)
    return "avx2";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "arm64_dotprod";
#else
    return "scalar";
#endif
}

extern "C" void certmaxsim_pack_docs_i8(
    const float*   __restrict__ p_f32,
    const int64_t* __restrict__ offsets,
    int32_t        n_docs,
    int32_t        d,
    int8_t*        __restrict__ out_p_i8,
    int32_t*       __restrict__ out_p_sum64,
    float*         __restrict__ out_doc_scale,
    float*         __restrict__ out_doc_rmax,
    float*         __restrict__ out_doc_nmax
) {
    for (int32_t doc = 0; doc < n_docs; ++doc) {
        const int64_t s0 = offsets[doc];
        const int64_t s1 = offsets[doc + 1];
        double max_abs = 0.0;
        for (int64_t b = s0; b < s1; ++b) {
            const float* row = p_f32 + b * d;
            for (int32_t c = 0; c < d; ++c) {
                double v = std::fabs((double)row[c]);
                if (v > max_abs) max_abs = v;
            }
        }
        // Positive symmetric scale (strictly immune to signed-scale max-magnitude ties)
        double scale = max_abs / 127.0;
        if (scale < 1e-12) scale = 1e-12;
        const float scale_f = (float)scale;
        const double scale_used = (double)scale_f;
        out_doc_scale[doc] = scale_f;

        double rmax = 0.0;
        double nmax = 0.0;
        for (int64_t b = s0; b < s1; ++b) {
            const float* row = p_f32 + b * d;
            int8_t* dst = out_p_i8 + b * d;
            double r2 = 0.0;
            double n2 = 0.0;
            int32_t s_i = 0;
            for (int32_t c = 0; c < d; ++c) {
                double v = (double)row[c];
                long q = std::lround(v / scale_used);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                int8_t qi = (int8_t)q;
                dst[c] = qi;
                s_i += (int32_t)qi;
                double recon = (double)qi * scale_used;
                double diff = v - recon;
                r2 += diff * diff;
                n2 += v * v;
            }
            out_p_sum64[b] = 64 * s_i;
            double rn = std::sqrt(r2);
            double nn = std::sqrt(n2);
            if (rn > rmax) rmax = rn;
            if (nn > nmax) nmax = nn;
        }
        // Upward-rounded float32 certificates (2 ULPs safety margin above FP64 sqrt)
        out_doc_rmax[doc] = next_up_f32(next_up_f32((float)rmax));
        out_doc_nmax[doc] = next_up_f32(next_up_f32((float)nmax));
    }
}

extern "C" void certmaxsim_int16xint8_screen(
    const int16_t* __restrict__ q_i16,
    const float*   __restrict__ q_scale,
    const float*   __restrict__ q_hat_norm,
    const float*   __restrict__ q_err_norm,
    const float*   __restrict__ q_tok_umax,
    int32_t        Lq,
    int32_t        d,
    const int8_t*  __restrict__ p_i8,
    const float*   __restrict__ doc_scale,
    const float*   __restrict__ doc_rmax,
    const float*   __restrict__ doc_nmax,
    const int64_t* __restrict__ offsets,
    int32_t        n_docs,
    float          eta_fp,
    float          prune_g,
    float*         __restrict__ out_M,
    float*         __restrict__ out_L,
    float*         __restrict__ out_U,
    uint8_t*       __restrict__ out_pruned
) {
    float rem_umax[512];
    const int32_t max_lq = (Lq < 512) ? Lq : 511;
    rem_umax[max_lq] = 0.0f;
    for (int32_t a = max_lq - 1; a >= 0; --a) {
        rem_umax[a] = rem_umax[a + 1] + q_tok_umax[a];
    }
    const bool use_prune = (prune_g > -1e8f);

    for (int32_t doc = 0; doc < n_docs; ++doc) {
        const int64_t s0 = offsets[doc];
        const int64_t s1 = offsets[doc + 1];
        const float ds = doc_scale[doc];
        const float dr = doc_rmax[doc];
        const float dn = doc_nmax[doc];
        float sum_M = 0.0f, sum_L = 0.0f, sum_U = 0.0f;
        bool is_pruned = false;

        // Single-pass 8-query-tiled loop covering BOTH full tiles and Lq%8 tail
        // (zero scalar reload penalty on unpadded queries!).
        for (int32_t a = 0; a < Lq; a += 8) {
            const int32_t rem = (Lq - a < 8) ? (Lq - a) : 8;
            const int16_t* q0 = q_i16 + (int64_t)(a + 0) * d;
            const int16_t* q1 = q_i16 + (int64_t)(a + (rem > 1 ? 1 : 0)) * d;
            const int16_t* q2 = q_i16 + (int64_t)(a + (rem > 2 ? 2 : 0)) * d;
            const int16_t* q3 = q_i16 + (int64_t)(a + (rem > 3 ? 3 : 0)) * d;
            const int16_t* q4 = q_i16 + (int64_t)(a + (rem > 4 ? 4 : 0)) * d;
            const int16_t* q5 = q_i16 + (int64_t)(a + (rem > 5 ? 5 : 0)) * d;
            const int16_t* q6 = q_i16 + (int64_t)(a + (rem > 6 ? 6 : 0)) * d;
            const int16_t* q7 = q_i16 + (int64_t)(a + (rem > 7 ? 7 : 0)) * d;
#if defined(__AVX2__)
            __m128i mx03 = _mm_set1_epi32(INT32_MIN);
            __m128i mx47 = _mm_set1_epi32(INT32_MIN);
#else
            int32_t mx[8] = {INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN};
#endif
            for (int64_t b = s0; b < s1; ++b) {
                const int8_t* pb = p_i8 + b * d;
#if defined(__AVX2__)
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
                __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
                int32_t c = 0;
                for (; c + 15 < d; c += 16) {
                    __m128i p8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + c));
                    __m256i p16 = _mm256_cvtepi8_epi16(p8);
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + c))));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + c))));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(p16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + c))));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(p16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + c))));
                    a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(p16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + c))));
                    a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(p16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q5 + c))));
                    a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(p16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q6 + c))));
                    a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(p16, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q7 + c))));
                }
                __m256i h03 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
                __m128i s03 = _mm_add_epi32(_mm256_castsi256_si128(h03), _mm256_extracti128_si256(h03, 1));
                __m256i h47 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
                __m128i s47 = _mm_add_epi32(_mm256_castsi256_si128(h47), _mm256_extracti128_si256(h47, 1));
                if (c < d) {
                    int32_t t[8];
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(t), s03);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(t + 4), s47);
                    for (; c < d; ++c) {
                        int32_t pv = (int32_t)pb[c];
                        t[0] += pv * (int32_t)q0[c]; t[1] += pv * (int32_t)q1[c];
                        t[2] += pv * (int32_t)q2[c]; t[3] += pv * (int32_t)q3[c];
                        t[4] += pv * (int32_t)q4[c]; t[5] += pv * (int32_t)q5[c];
                        t[6] += pv * (int32_t)q6[c]; t[7] += pv * (int32_t)q7[c];
                    }
                    s03 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t));
                    s47 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t + 4));
                }
                mx03 = _mm_max_epi32(mx03, s03);
                mx47 = _mm_max_epi32(mx47, s47);
#else
                int32_t dv[8] = {0,0,0,0,0,0,0,0};
                for (int32_t c = 0; c < d; ++c) {
                    int32_t pv = (int32_t)pb[c];
                    dv[0] += pv * (int32_t)q0[c]; dv[1] += pv * (int32_t)q1[c];
                    dv[2] += pv * (int32_t)q2[c]; dv[3] += pv * (int32_t)q3[c];
                    dv[4] += pv * (int32_t)q4[c]; dv[5] += pv * (int32_t)q5[c];
                    dv[6] += pv * (int32_t)q6[c]; dv[7] += pv * (int32_t)q7[c];
                }
                for (int k = 0; k < rem; ++k) if (dv[k] > mx[k]) mx[k] = dv[k];
#endif
            }
            int32_t mxs[8];
#if defined(__AVX2__)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(mxs), mx03);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(mxs + 4), mx47);
#else
            for (int k = 0; k < rem; ++k) mxs[k] = mx[k];
#endif
            for (int k = 0; k < rem; ++k) {
                float mid = (float)mxs[k] * (q_scale[a + k] * ds);
                float err = q_hat_norm[a + k] * dr + q_err_norm[a + k] * dn + eta_fp;
                sum_M += mid;
                sum_L += (mid - err);
                sum_U += (mid + err);
            }
            if (use_prune && (a + 8 < Lq) && (a + 8 <= max_lq)) {
                float u_tot = sum_U + rem_umax[a + 8];
                if (u_tot < prune_g) {
                    sum_U = u_tot;
                    is_pruned = true;
                    break;
                }
            }
        }
        out_M[doc] = sum_M;
        out_L[doc] = sum_L;
        out_U[doc] = sum_U;
        out_pruned[doc] = is_pruned ? 1 : 0;
    }
}

extern "C" void certmaxsim_int8xint8_screen(
    const uint8_t* __restrict__ q_u7,
    const float*   __restrict__ q_scale,
    const float*   __restrict__ q_hat_norm,
    const float*   __restrict__ q_err_norm,
    const float*   __restrict__ q_tok_umax,
    int32_t        Lq,
    int32_t        d,
    const int8_t*  __restrict__ p_i8,
    const int32_t* __restrict__ p_sum64,
    const float*   __restrict__ doc_scale,
    const float*   __restrict__ doc_rmax,
    const float*   __restrict__ doc_nmax,
    const int64_t* __restrict__ offsets,
    int32_t        n_docs,
    float          eta_fp,
    float          prune_g,
    float*         __restrict__ out_M,
    float*         __restrict__ out_L,
    float*         __restrict__ out_U,
    uint8_t*       __restrict__ out_pruned
) {
    float rem_umax[512];
    const int32_t max_lq = (Lq < 512) ? Lq : 511;
    rem_umax[max_lq] = 0.0f;
    for (int32_t a = max_lq - 1; a >= 0; --a) {
        rem_umax[a] = rem_umax[a + 1] + q_tok_umax[a];
    }
    const bool use_prune = (prune_g > -1e8f);
#if defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif

    for (int32_t doc = 0; doc < n_docs; ++doc) {
        const int64_t s0 = offsets[doc];
        const int64_t s1 = offsets[doc + 1];
        const float ds = doc_scale[doc];
        const float dr = doc_rmax[doc];
        const float dn = doc_nmax[doc];
        float sum_M = 0.0f, sum_L = 0.0f, sum_U = 0.0f;
        bool is_pruned = false;

        // Single-pass 8-query-tiled loop covering BOTH full tiles and Lq%8 tail
        // (eliminates the scalar Lq%8 tail slowdown on unpadded queries).
        for (int32_t a = 0; a < Lq; a += 8) {
            const int32_t rem = (Lq - a < 8) ? (Lq - a) : 8;
            const uint8_t* q0 = q_u7 + (int64_t)(a + 0) * d;
            const uint8_t* q1 = q_u7 + (int64_t)(a + (rem > 1 ? 1 : 0)) * d;
            const uint8_t* q2 = q_u7 + (int64_t)(a + (rem > 2 ? 2 : 0)) * d;
            const uint8_t* q3 = q_u7 + (int64_t)(a + (rem > 3 ? 3 : 0)) * d;
            const uint8_t* q4 = q_u7 + (int64_t)(a + (rem > 4 ? 4 : 0)) * d;
            const uint8_t* q5 = q_u7 + (int64_t)(a + (rem > 5 ? 5 : 0)) * d;
            const uint8_t* q6 = q_u7 + (int64_t)(a + (rem > 6 ? 6 : 0)) * d;
            const uint8_t* q7 = q_u7 + (int64_t)(a + (rem > 7 ? 7 : 0)) * d;
#if defined(__AVX2__)
            __m128i mx03 = _mm_set1_epi32(INT32_MIN);
            __m128i mx47 = _mm_set1_epi32(INT32_MIN);
#else
            int32_t mx[8] = {INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN,INT32_MIN};
#endif
            for (int64_t b = s0; b < s1; ++b) {
                const int8_t* pb = p_i8 + b * d;
                const int32_t bias = p_sum64[b];
#if defined(__AVX2__)
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
                __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
                __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
                int32_t c = 0;
                for (; c + 31 < d; c += 32) {
                    __m256i pv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + c));
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + c)), pv), ones16));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + c)), pv), ones16));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q2 + c)), pv), ones16));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q3 + c)), pv), ones16));
                    a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + c)), pv), ones16));
                    a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q5 + c)), pv), ones16));
                    a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q6 + c)), pv), ones16));
                    a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q7 + c)), pv), ones16));
                }
                __m256i h03 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
                __m128i s03 = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(h03), _mm256_extracti128_si256(h03, 1)), _mm_set1_epi32(bias));
                __m256i h47 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
                __m128i s47 = _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(h47), _mm256_extracti128_si256(h47, 1)), _mm_set1_epi32(bias));
                if (c < d) {
                    int32_t t[8];
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(t), s03);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(t + 4), s47);
                    // Note: bias = 64 * sum_{all c} pb[c] already subtracted above, so tail uses raw q_u7[c]!
                    for (; c < d; ++c) {
                        int32_t pv = (int32_t)pb[c];
                        t[0] += pv * (int32_t)q0[c]; t[1] += pv * (int32_t)q1[c];
                        t[2] += pv * (int32_t)q2[c]; t[3] += pv * (int32_t)q3[c];
                        t[4] += pv * (int32_t)q4[c]; t[5] += pv * (int32_t)q5[c];
                        t[6] += pv * (int32_t)q6[c]; t[7] += pv * (int32_t)q7[c];
                    }
                    s03 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t));
                    s47 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(t + 4));
                }
                mx03 = _mm_max_epi32(mx03, s03);
                mx47 = _mm_max_epi32(mx47, s47);
#elif defined(__ARM_FEATURE_DOTPROD)
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                int32x4_t a4 = vdupq_n_s32(0), a5 = vdupq_n_s32(0), a6 = vdupq_n_s32(0), a7 = vdupq_n_s32(0);
                const int8x16_t s64 = vdupq_n_s8(64);
                int32_t c = 0;
                for (; c + 15 < d; c += 16) {
                    int8x16_t pv = vld1q_s8(pb + c);
                    a0 = vdotq_s32(a0, pv, vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(q0 + c)), s64));
                    a1 = vdotq_s32(a1, pv, vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(q1 + c)), s64));
                    a2 = vdotq_s32(a2, pv, vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(q2 + c)), s64));
                    a3 = vdotq_s32(a3, pv, vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(q3 + c)), s64));
                    a4 = vdotq_s32(a4, pv, vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(q4 + c)), s64));
                    a5 = vdotq_s32(a5, pv, vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(q5 + c)), s64));
                    a6 = vdotq_s32(a6, pv, vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(q6 + c)), s64));
                    a7 = vdotq_s32(a7, pv, vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(q7 + c)), s64));
                }
                int32_t dv[8] = {
                    vaddvq_s32(a0), vaddvq_s32(a1), vaddvq_s32(a2), vaddvq_s32(a3),
                    vaddvq_s32(a4), vaddvq_s32(a5), vaddvq_s32(a6), vaddvq_s32(a7)
                };
                for (; c < d; ++c) {
                    int32_t pv = (int32_t)pb[c];
                    dv[0] += pv * ((int32_t)q0[c] - 64); dv[1] += pv * ((int32_t)q1[c] - 64);
                    dv[2] += pv * ((int32_t)q2[c] - 64); dv[3] += pv * ((int32_t)q3[c] - 64);
                    dv[4] += pv * ((int32_t)q4[c] - 64); dv[5] += pv * ((int32_t)q5[c] - 64);
                    dv[6] += pv * ((int32_t)q6[c] - 64); dv[7] += pv * ((int32_t)q7[c] - 64);
                }
                for (int k = 0; k < rem; ++k) if (dv[k] > mx[k]) mx[k] = dv[k];
#else
                (void)bias;
                int32_t dv[8] = {0,0,0,0,0,0,0,0};
                for (int32_t c = 0; c < d; ++c) {
                    int32_t pv = (int32_t)pb[c];
                    dv[0] += pv * ((int32_t)q0[c] - 64); dv[1] += pv * ((int32_t)q1[c] - 64);
                    dv[2] += pv * ((int32_t)q2[c] - 64); dv[3] += pv * ((int32_t)q3[c] - 64);
                    dv[4] += pv * ((int32_t)q4[c] - 64); dv[5] += pv * ((int32_t)q5[c] - 64);
                    dv[6] += pv * ((int32_t)q6[c] - 64); dv[7] += pv * ((int32_t)q7[c] - 64);
                }
                for (int k = 0; k < rem; ++k) if (dv[k] > mx[k]) mx[k] = dv[k];
#endif
            }
            int32_t mxs[8];
#if defined(__AVX2__)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(mxs), mx03);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(mxs + 4), mx47);
#else
            for (int k = 0; k < rem; ++k) mxs[k] = mx[k];
#endif
            for (int k = 0; k < rem; ++k) {
                float mid = (float)mxs[k] * (q_scale[a + k] * ds);
                float err = q_hat_norm[a + k] * dr + q_err_norm[a + k] * dn + eta_fp;
                sum_M += mid;
                sum_L += (mid - err);
                sum_U += (mid + err);
            }
            if (use_prune && (a + 8 < Lq) && (a + 8 <= max_lq)) {
                float u_tot = sum_U + rem_umax[a + 8];
                if (u_tot < prune_g) {
                    sum_U = u_tot;
                    is_pruned = true;
                    break;
                }
            }
        }
        out_M[doc] = sum_M;
        out_L[doc] = sum_L;
        out_U[doc] = sum_U;
        out_pruned[doc] = is_pruned ? 1 : 0;
    }
}

extern "C" void certmaxsim_exact_fp32_subset(
    const float*   __restrict__ q_f32,
    int32_t        Lq,
    int32_t        d,
    const float*   __restrict__ p_f32,
    const int64_t* __restrict__ offsets,
    const int64_t* __restrict__ doc_ids,
    int32_t        n_sub,
    float*         __restrict__ out_scores
) {
    for (int32_t idx = 0; idx < n_sub; ++idx) {
        const int64_t doc = doc_ids[idx];
        const int64_t s0 = offsets[doc];
        const int64_t s1 = offsets[doc + 1];
        float total = 0.0f;
        for (int32_t a = 0; a < Lq; ++a) {
            const float* qa = q_f32 + (int64_t)a * d;
            float best = -std::numeric_limits<float>::infinity();
            for (int64_t b = s0; b < s1; ++b) {
                const float* pb = p_f32 + b * d;
                float acc = 0.0f;
                for (int32_t c = 0; c < d; ++c) {
                    acc += qa[c] * pb[c];
                }
                if (acc > best) best = acc;
            }
            total += best;
        }
        out_scores[idx] = (total == 0.0f) ? 0.0f : total;
    }
}

extern "C" void certmaxsim_exact_fp64_subset(
    const float*   __restrict__ q_f32,
    int32_t        Lq,
    int32_t        d,
    const float*   __restrict__ p_f32,
    const int64_t* __restrict__ offsets,
    const int64_t* __restrict__ doc_ids,
    int32_t        n_sub,
    double*        __restrict__ out_scores
) {
    for (int32_t idx = 0; idx < n_sub; ++idx) {
        const int64_t doc = doc_ids[idx];
        const int64_t s0 = offsets[doc];
        const int64_t s1 = offsets[doc + 1];
        double total = 0.0;
        for (int32_t a = 0; a < Lq; ++a) {
            const float* qa = q_f32 + (int64_t)a * d;
            double best = -std::numeric_limits<double>::infinity();
            for (int64_t b = s0; b < s1; ++b) {
                const float* pb = p_f32 + b * d;
                double acc = 0.0;
                for (int32_t c = 0; c < d; ++c) {
                    acc += (double)qa[c] * (double)pb[c];
                }
                if (acc > best) best = acc;
            }
            total += best;
        }
        out_scores[idx] = canon_zero_f64(total);
    }
}
