"""Exact FP32 brute-force and FP64 canonical tie-break boundary referee (NC1/NC2/NC4)."""
from __future__ import annotations
import numpy as np
from ._lib import load_lib, c_f32_p, c_f64_p, c_i64_p


def compute_fp_guards(Lq: int, d: int) -> tuple[float, float]:
    """Conservative IEEE-754 float32 rounding guards (eta_fp per token, tau_bnd per doc)."""
    eps32 = float(np.finfo(np.float32).eps)
    eta_fp = float(np.nextafter(np.float32(32.0 * d * eps32), np.float32(np.inf)))
    tau_bnd = float(max(1e-4, 64.0 * max(Lq, 1) * max(d, 1) * eps32))
    return eta_fp, tau_bnd


def exact_fp32_subset(q_f32: np.ndarray, p_f32: np.ndarray, offsets: np.ndarray, doc_ids: np.ndarray) -> np.ndarray:
    lib, _ = load_lib()
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    p = np.ascontiguousarray(p_f32, dtype=np.float32)
    off = np.ascontiguousarray(offsets, dtype=np.int64)
    ids = np.ascontiguousarray(doc_ids, dtype=np.int64)
    out = np.empty((len(ids),), dtype=np.float32)
    if len(ids) > 0:
        lib.certmaxsim_exact_fp32_subset(
            q.ctypes.data_as(c_f32_p), int(q.shape[0]), int(q.shape[1]),
            p.ctypes.data_as(c_f32_p), off.ctypes.data_as(c_i64_p),
            ids.ctypes.data_as(c_i64_p), int(len(ids)), out.ctypes.data_as(c_f32_p),
        )
    return out


def exact_fp64_subset(q_f32: np.ndarray, p_f32: np.ndarray, offsets: np.ndarray, doc_ids: np.ndarray) -> np.ndarray:
    lib, _ = load_lib()
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    p = np.ascontiguousarray(p_f32, dtype=np.float32)
    off = np.ascontiguousarray(offsets, dtype=np.int64)
    ids = np.ascontiguousarray(doc_ids, dtype=np.int64)
    out = np.empty((len(ids),), dtype=np.float64)
    if len(ids) > 0:
        lib.certmaxsim_exact_fp64_subset(
            q.ctypes.data_as(c_f32_p), int(q.shape[0]), int(q.shape[1]),
            p.ctypes.data_as(c_f32_p), off.ctypes.data_as(c_i64_p),
            ids.ctypes.data_as(c_i64_p), int(len(ids)), out.ctypes.data_as(c_f64_p),
        )
    return out


def brute_force_fp32_maxsim(
    q_f32: np.ndarray,
    p_f32: np.ndarray,
    offsets: np.ndarray,
    block_docs: int = 2048,
) -> np.ndarray:
    """Tuned BLAS (NumPy SGEMM) exact FP32 brute-force MaxSim baseline B0 (zero PyTorch needed)."""
    q = np.ascontiguousarray(q_f32, dtype=np.float32)
    p = np.ascontiguousarray(p_f32, dtype=np.float32)
    off = np.ascontiguousarray(offsets, dtype=np.int64)
    n_docs = len(off) - 1
    out = np.empty((n_docs,), dtype=np.float32)
    for d0 in range(0, n_docs, block_docs):
        d1 = min(n_docs, d0 + block_docs)
        t0, t1 = int(off[d0]), int(off[d1])
        dots = p[t0:t1] @ q.T  # [nt, Lq] via NumPy OpenBLAS/MKL SGEMM
        loc_off = (off[d0:d1] - t0).astype(np.intp)
        # Fast vectorized segmented reduce-max over document token spans
        doc_max = np.maximum.reduceat(dots, loc_off, axis=0)
        out[d0:d1] = np.sum(doc_max, axis=1, dtype=np.float32)
    out[out == 0.0] = 0.0
    return out


def canonical_topk(
    scores_f32: np.ndarray,
    q_f32: np.ndarray,
    p_f32: np.ndarray,
    offsets: np.ndarray,
    k: int,
    tau_bnd: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Canonical exact top-k: FP64 boundary tie resolution + ascending doc_id tie-break."""
    n_docs = len(scores_f32)
    if k <= 0 or k > n_docs:
        raise ValueError(f"k={k} out of range [1, {n_docs}]")
    if tau_bnd is None:
        _, tau_bnd = compute_fp_guards(int(q_f32.shape[0]), int(q_f32.shape[1]))
    s_k = float(np.partition(scores_f32, n_docs - k)[n_docs - k])
    cands = np.flatnonzero(scores_f32 >= (s_k - tau_bnd)).astype(np.int64)
    s64 = exact_fp64_subset(q_f32, p_f32, offsets, cands)
    order = np.lexsort((cands, -s64))[:k]
    return cands[order].astype(np.int64), s64[order].astype(np.float64), int(len(cands))
