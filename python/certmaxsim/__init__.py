"""certmaxsim — Certified-Exact INT8/INT16 Exact-Leader MaxSim Retrieval.

Sole certified backend: CPU x86-64 AVX2 single-thread (ARM64 unmeasured/experimental; GPU experimental/unfused).
Optional GPU backend: explicitly experimental/unfused (see cpp/src/cuda_dp4a.cu).
Zero network calls, zero PyTorch/Transformers dependency at runtime.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np

from ._lib import load_lib, c_f32_p, c_i8_p, c_u8_p, c_i16_p, c_i32_p, c_i64_p
from .referee import (
    brute_force_fp32_maxsim,
    canonical_topk,
    compute_fp_guards,
    exact_fp32_subset,
    exact_fp64_subset,
)

__version__ = "0.1.0"
__all__ = [
    "ExactMaxSimIndex",
    "brute_force_fp32_maxsim",
    "canonical_topk",
    "get_backend_info",
]


def get_backend_info() -> dict:
    """Return compiled native library ISA, SHA-256, and backend status."""
    _, meta = load_lib()
    return {
        **meta,
        "primary_certified_backend": "cpu_avx2_1t",
        "arm64_status": "unmeasured_experimental",
        "gpu_backend_status": "experimental/unfused",
        "exactness_scope": "0_diffs_on_1296_tested_evals_plus_nc2_kill_switch",
        "version": __version__,
    }


@dataclass
class ExactMaxSimIndex:
    """Certified-exact multi-vector MaxSim index (INT16xINT8 default; INT8xINT8 fast mode)."""

    doc_tokens_fp32: np.ndarray
    doc_offsets: np.ndarray
    p_i8: np.ndarray
    p_sum64: np.ndarray
    doc_scale: np.ndarray
    doc_rmax: np.ndarray
    doc_nmax: np.ndarray
    max_dn: float
    mode: str
    pack_ms: float

    @property
    def n_docs(self) -> int:
        return int(len(self.doc_offsets) - 1)

    @property
    def dim(self) -> int:
        return int(self.doc_tokens_fp32.shape[1])

    @classmethod
    def pack(
        cls,
        doc_tokens_fp32: np.ndarray,
        doc_offsets: np.ndarray,
        mode: str = "int16xint8",
    ) -> "ExactMaxSimIndex":
        """Pack FP32 document token embeddings once into symmetric positive-scale INT8."""
        if mode not in ("int16xint8", "int8xint8"):
            raise ValueError(f"Unsupported mode={mode!r}; choose 'int16xint8' (default) or 'int8xint8'.")
        p_f32 = np.ascontiguousarray(doc_tokens_fp32, dtype=np.float32)
        off = np.ascontiguousarray(doc_offsets, dtype=np.int64)
        if p_f32.ndim != 2:
            raise ValueError(f"doc_tokens_fp32 must be 2D [n_tokens, d], got shape {p_f32.shape}")
        if off.ndim != 1 or len(off) < 2 or off[0] != 0 or off[-1] != len(p_f32):
            raise ValueError("doc_offsets must be 1D starting at 0 and ending at len(doc_tokens_fp32).")
        if np.any(np.diff(off) <= 0):
            raise ValueError("Every document must have at least 1 token (strictly increasing doc_offsets).")

        n_docs = len(off) - 1
        n_tok, d = int(p_f32.shape[0]), int(p_f32.shape[1])
        p_i8 = np.empty((n_tok, d), dtype=np.int8)
        p_sum64 = np.empty((n_tok,), dtype=np.int32)
        doc_scale = np.empty((n_docs,), dtype=np.float32)
        doc_rmax = np.empty((n_docs,), dtype=np.float32)
        doc_nmax = np.empty((n_docs,), dtype=np.float32)

        lib, _ = load_lib()
        t0 = time.perf_counter()
        lib.certmaxsim_pack_docs_i8(
            p_f32.ctypes.data_as(c_f32_p),
            off.ctypes.data_as(c_i64_p),
            n_docs,
            d,
            p_i8.ctypes.data_as(c_i8_p),
            p_sum64.ctypes.data_as(c_i32_p),
            doc_scale.ctypes.data_as(c_f32_p),
            doc_rmax.ctypes.data_as(c_f32_p),
            doc_nmax.ctypes.data_as(c_f32_p),
        )
        pack_ms = (time.perf_counter() - t0) * 1000.0
        return cls(
            doc_tokens_fp32=p_f32,
            doc_offsets=off,
            p_i8=p_i8,
            p_sum64=p_sum64,
            doc_scale=doc_scale,
            doc_rmax=doc_rmax,
            doc_nmax=doc_nmax,
            max_dn=float(np.max(doc_nmax)),
            mode=mode,
            pack_ms=pack_ms,
        )

    def screen(
        self,
        query_tokens_fp32: np.ndarray,
        mode: str | None = None,
        zero_radius_nc2: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run Stage-1 certified integer screen returning (midpoint_M, lower_L, upper_U)."""
        use_mode = mode or self.mode
        if use_mode not in ("int16xint8", "int8xint8"):
            raise ValueError(f"Unsupported mode={use_mode!r}")
        q32 = np.ascontiguousarray(query_tokens_fp32, dtype=np.float32)
        if q32.ndim != 2 or q32.shape[1] != self.dim:
            raise ValueError(f"Expected query shape [Lq, {self.dim}], got {q32.shape}")
        Lq, d = int(q32.shape[0]), int(q32.shape[1])
        q64 = q32.astype(np.float64)
        n_docs = self.n_docs
        eta_fp, _ = compute_fp_guards(Lq, d)
        eta_use = 0.0 if zero_radius_nc2 else eta_fp
        doc_r_use = np.zeros_like(self.doc_rmax) if zero_radius_nc2 else self.doc_rmax

        out_M = np.empty((n_docs,), dtype=np.float32)
        out_L = np.empty((n_docs,), dtype=np.float32)
        out_U = np.empty((n_docs,), dtype=np.float32)
        out_P = np.empty((n_docs,), dtype=np.uint8)
        q_umax = np.nextafter((np.linalg.norm(q64, axis=1) * self.max_dn + eta_use).astype(np.float32), np.float32(np.inf))

        lib, _ = load_lib()
        if use_mode == "int16xint8":
            q_s = np.maximum(np.max(np.abs(q64), axis=1) / 32767.0, 1e-12)
            q_i16 = np.ascontiguousarray(np.clip(np.rint(q64 / q_s[:, None]), -32767, 32767).astype(np.int16))
            qh = q_i16.astype(np.float64) * q_s[:, None]
            qn = np.nextafter(np.linalg.norm(qh, axis=1).astype(np.float32), np.float32(np.inf))
            qe = np.zeros((Lq,), dtype=np.float32) if zero_radius_nc2 else np.nextafter(
                np.linalg.norm(q64 - qh, axis=1).astype(np.float32), np.float32(np.inf)
            )
            qs_f = np.ascontiguousarray(q_s, dtype=np.float32)
            lib.certmaxsim_int16xint8_screen(
                q_i16.ctypes.data_as(c_i16_p), qs_f.ctypes.data_as(c_f32_p),
                qn.ctypes.data_as(c_f32_p), qe.ctypes.data_as(c_f32_p),
                q_umax.ctypes.data_as(c_f32_p), Lq, d,
                self.p_i8.ctypes.data_as(c_i8_p), self.doc_scale.ctypes.data_as(c_f32_p),
                doc_r_use.ctypes.data_as(c_f32_p), self.doc_nmax.ctypes.data_as(c_f32_p),
                self.doc_offsets.ctypes.data_as(c_i64_p), n_docs,
                eta_use, -1e9,
                out_M.ctypes.data_as(c_f32_p), out_L.ctypes.data_as(c_f32_p),
                out_U.ctypes.data_as(c_f32_p), out_P.ctypes.data_as(c_u8_p),
            )
        else:
            q_s = np.maximum(np.max(np.abs(q64), axis=1) / 63.0, 1e-12)
            q_i7 = np.clip(np.rint(q64 / q_s[:, None]), -63, 63).astype(np.int16)
            q_u7 = np.ascontiguousarray((q_i7 + 64).astype(np.uint8))
            qh = q_i7.astype(np.float64) * q_s[:, None]
            qn = np.nextafter(np.linalg.norm(qh, axis=1).astype(np.float32), np.float32(np.inf))
            qe = np.zeros((Lq,), dtype=np.float32) if zero_radius_nc2 else np.nextafter(
                np.linalg.norm(q64 - qh, axis=1).astype(np.float32), np.float32(np.inf)
            )
            qs_f = np.ascontiguousarray(q_s, dtype=np.float32)
            lib.certmaxsim_int8xint8_screen(
                q_u7.ctypes.data_as(c_u8_p), qs_f.ctypes.data_as(c_f32_p),
                qn.ctypes.data_as(c_f32_p), qe.ctypes.data_as(c_f32_p),
                q_umax.ctypes.data_as(c_f32_p), Lq, d,
                self.p_i8.ctypes.data_as(c_i8_p), self.p_sum64.ctypes.data_as(c_i32_p),
                self.doc_scale.ctypes.data_as(c_f32_p), doc_r_use.ctypes.data_as(c_f32_p),
                self.doc_nmax.ctypes.data_as(c_f32_p), self.doc_offsets.ctypes.data_as(c_i64_p), n_docs,
                eta_use, -1e9,
                out_M.ctypes.data_as(c_f32_p), out_L.ctypes.data_as(c_f32_p),
                out_U.ctypes.data_as(c_f32_p), out_P.ctypes.data_as(c_u8_p),
            )
        return out_M, out_L, out_U

    def search(
        self,
        query_tokens_fp32: np.ndarray,
        k: int = 10,
        mode: str | None = None,
        certify_fp64_boundary: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Certified-exact top-k search: bitwise-identical canonical top-k vs FP32+FP64 brute force."""
        n_docs = self.n_docs
        if k <= 0 or k > n_docs:
            raise ValueError(f"k={k} out of range [1, {n_docs}]")
        q32 = np.ascontiguousarray(query_tokens_fp32, dtype=np.float32)
        Lq, d = int(q32.shape[0]), int(q32.shape[1])
        _, tau_bnd = compute_fp_guards(Lq, d)

        out_M, out_L, out_U = self.screen(q32, mode=mode)
        leader_ids = np.argpartition(out_M, n_docs - k)[n_docs - k:].astype(np.int64)
        leader_s32 = exact_fp32_subset(q32, self.doc_tokens_fp32, self.doc_offsets, leader_ids)
        g = max(float(np.min(leader_s32)), float(np.partition(out_L, n_docs - k)[n_docs - k]))

        surv_all = np.flatnonzero(out_U >= (g - tau_bnd)).astype(np.int64)
        unseen = np.setdiff1d(surv_all, leader_ids, assume_unique=True)
        if len(unseen) > 0:
            un_s32 = exact_fp32_subset(q32, self.doc_tokens_fp32, self.doc_offsets, unseen)
            eval_ids = np.concatenate([leader_ids, unseen])
            eval_s32 = np.concatenate([leader_s32, un_s32])
        else:
            eval_ids, eval_s32 = leader_ids, leader_s32

        fallback = False
        if int(np.sum(eval_s32 >= (g - tau_bnd))) < k:
            fallback = True
            full_s32 = brute_force_fp32_maxsim(q32, self.doc_tokens_fp32, self.doc_offsets)
            top_ids, top_scores, n_bnd = canonical_topk(full_s32, q32, self.doc_tokens_fp32, self.doc_offsets, k, tau_bnd)
        else:
            s_k = float(np.partition(eval_s32, len(eval_s32) - k)[len(eval_s32) - k])
            if certify_fp64_boundary:
                top_c = eval_ids[eval_s32 >= (s_k - tau_bnd)]
                s64_c = exact_fp64_subset(q32, self.doc_tokens_fp32, self.doc_offsets, top_c)
                order = np.lexsort((top_c, -s64_c))[:k]
                top_ids = top_c[order].astype(np.int64)
                top_scores = s64_c[order].astype(np.float64)
                n_bnd = int(len(top_c))
            else:
                order = np.lexsort((eval_ids, -eval_s32))[:k]
                top_ids = eval_ids[order].astype(np.int64)
                top_scores = eval_s32[order].astype(np.float64)
                n_bnd = 0

        surv_frac = float(len(eval_ids)) / float(n_docs)
        stats = {
            "n_docs": n_docs,
            "n_survivors": int(len(eval_ids)),
            "survivor_frac": round(surv_frac, 6),
            "prune_frac": round(1.0 - surv_frac, 6),
            "fallback": fallback,
            "n_boundary_fp64": n_bnd,
            "mode": mode or self.mode,
        }
        return top_ids, top_scores, stats
