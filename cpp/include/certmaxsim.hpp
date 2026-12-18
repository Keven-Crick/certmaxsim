#pragma once
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Query ISA capability string ("avx2", "arm64_dotprod", "scalar")
const char* certmaxsim_isa_name(void);

// Pack FP32 document tokens [n_tok, d] into symmetric positive-scale INT8
// with exact upward-rounded residual norms (doc_rmax) and token norms (doc_nmax).
void certmaxsim_pack_docs_i8(
    const float*   p_f32,
    const int64_t* offsets,
    int32_t        n_docs,
    int32_t        d,
    int8_t*        out_p_i8,
    int32_t*       out_p_sum64,
    float*         out_doc_scale,
    float*         out_doc_rmax,
    float*         out_doc_nmax
);

// Certified INT16xINT8 Exact-Leader Stage-1 screen (universal tight-margin default).
// Handles ALL Lq >= 1 in a single DRAM pass per 8-query tile (no scalar Lq%8 tail reload).
void certmaxsim_int16xint8_screen(
    const int16_t* q_i16,
    const float*   q_scale,
    const float*   q_hat_norm,
    const float*   q_err_norm,
    const float*   q_tok_umax,
    int32_t        Lq,
    int32_t        d,
    const int8_t*  p_i8,
    const float*   doc_scale,
    const float*   doc_rmax,
    const float*   doc_nmax,
    const int64_t* offsets,
    int32_t        n_docs,
    float          eta_fp,
    float          prune_g,
    float*         out_M,
    float*         out_L,
    float*         out_U,
    uint8_t*       out_pruned
);

// Certified INT8xINT8 (u7 x i8) Exact-Leader Stage-1 screen (saturation-free fast mode).
// Handles ALL Lq >= 1 in a single DRAM pass per 8-query tile (no scalar Lq%8 tail reload).
void certmaxsim_int8xint8_screen(
    const uint8_t* q_u7,
    const float*   q_scale,
    const float*   q_hat_norm,
    const float*   q_err_norm,
    const float*   q_tok_umax,
    int32_t        Lq,
    int32_t        d,
    const int8_t*  p_i8,
    const int32_t* p_sum64,
    const float*   doc_scale,
    const float*   doc_rmax,
    const float*   doc_nmax,
    const int64_t* offsets,
    int32_t        n_docs,
    float          eta_fp,
    float          prune_g,
    float*         out_M,
    float*         out_L,
    float*         out_U,
    uint8_t*       out_pruned
);

// Exact FP32 MaxSim for a subset of doc IDs (compiled with -ffp-contract=off -fno-fast-math).
void certmaxsim_exact_fp32_subset(
    const float*   q_f32,
    int32_t        Lq,
    int32_t        d,
    const float*   p_f32,
    const int64_t* offsets,
    const int64_t* doc_ids,
    int32_t        n_sub,
    float*         out_scores
);

// Exact FP64 MaxSim for boundary tie certification (-ffp-contract=off -fno-fast-math).
void certmaxsim_exact_fp64_subset(
    const float*   q_f32,
    int32_t        Lq,
    int32_t        d,
    const float*   p_f32,
    const int64_t* offsets,
    const int64_t* doc_ids,
    int32_t        n_sub,
    double*        out_scores
);

#ifdef __cplusplus
}
#endif
