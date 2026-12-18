// EXPERIMENTAL / UNFUSED OPTIONAL CUDA DP4A BACKEND (compiled only with --with-cuda).
// Single-threaded CPU AVX2 is the sole certified release backend
// (1.52x-2.03x over 1T MKL). GPU remains explicitly experimental until a fused CUDA
// MaxSim kernel clears >=1.50x over cuBLAS FP32 B0 with zero exactness diffs.
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

__global__ void certmaxsim_dp4a_kernel(
    const int8_t*  __restrict__ q_i8,
    const float*   __restrict__ q_scale,
    const float*   __restrict__ q_hat_norm,
    const float*   __restrict__ q_err_norm,
    int32_t        Lq,
    int32_t        d_pad4,
    const int8_t*  __restrict__ p_i8,
    const float*   __restrict__ doc_scale,
    const float*   __restrict__ doc_rmax,
    const float*   __restrict__ doc_nmax,
    const int64_t* __restrict__ offsets,
    int32_t        n_docs,
    float          eta_fp,
    float*         __restrict__ out_M,
    float*         __restrict__ out_L,
    float*         __restrict__ out_U
) {
    const int32_t doc = blockIdx.x * blockDim.x + threadIdx.x;
    if (doc >= n_docs) return;
    const int64_t s0 = offsets[doc];
    const int64_t s1 = offsets[doc + 1];
    const float ds = doc_scale[doc], dr = doc_rmax[doc], dn = doc_nmax[doc];
    const int32_t d4 = d_pad4 >> 2;
    float sum_M = 0.0f, sum_L = 0.0f, sum_U = 0.0f;
    for (int32_t a = 0; a < Lq; ++a) {
        const int32_t* qa4 = reinterpret_cast<const int32_t*>(q_i8 + (int64_t)a * d_pad4);
        int32_t best = INT32_MIN;
        for (int64_t b = s0; b < s1; ++b) {
            const int32_t* pb4 = reinterpret_cast<const int32_t*>(p_i8 + b * d_pad4);
            int32_t acc = 0;
            for (int32_t c = 0; c < d4; ++c) {
                acc = __dp4a(qa4[c], pb4[c], acc);
            }
            if (acc > best) best = acc;
        }
        float mid = (float)best * (q_scale[a] * ds);
        float err = q_hat_norm[a] * dr + q_err_norm[a] * dn + eta_fp;
        sum_M += mid;
        sum_L += (mid - err);
        sum_U += (mid + err);
    }
    out_M[doc] = sum_M;
    out_L[doc] = sum_L;
    out_U[doc] = sum_U;
}
