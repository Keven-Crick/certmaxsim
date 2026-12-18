"""Built-in NC1-NC4 verification & drop-in cache CLI for certmaxsim."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

from . import ExactMaxSimIndex, brute_force_fp32_maxsim, canonical_topk, get_backend_info
from .referee import exact_fp64_subset


def run_nc1_adversarial() -> dict:
    """NC1: 4-way exact tie at rank k + opposite-sign max-magnitude ties + +/-1 ULP near-ties."""
    rng = np.random.default_rng(20261218)
    d = 128
    base = np.zeros((d,), dtype=np.float32)
    base[0] = 0.5
    base[1] = -0.5  # opposite-sign max-magnitude tie (Paper #1 signed-scale class)
    base[2] = 0.5
    base /= np.linalg.norm(base)

    docs = []
    # 4 identical docs at ids 3, 7, 11, 15 -> exact 4-way tie
    for i in range(64):
        if i in (3, 7, 11, 15):
            toks = np.tile(base, (8, 1))
        elif i == 20:
            v = base.copy()
            v[0] = np.nextafter(v[0], np.float32(np.inf))  # +1 ULP
            toks = np.tile(v, (8, 1))
        elif i == 21:
            v = base.copy()
            v[0] = np.nextafter(v[0], np.float32(-np.inf))  # -1 ULP
            toks = np.tile(v, (8, 1))
        else:
            v = rng.standard_normal((8, d)).astype(np.float32)
            v *= 0.2 / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
            toks = v
        docs.append(toks)
    p = np.vstack(docs).astype(np.float32)
    off = np.arange(0, 65 * 8, 8, dtype=np.int64)
    q = np.tile(base, (16, 1)).astype(np.float32)

    ref_s32 = brute_force_fp32_maxsim(q, p, off)
    ref_ids, _, _ = canonical_topk(ref_s32, q, p, off, k=4)
    for mode in ("int16xint8", "int8xint8"):
        idx = ExactMaxSimIndex.pack(p, off, mode=mode)
        got_ids, _, _ = idx.search(q, k=4)
        if not np.array_equal(got_ids, ref_ids):
            return {"status": "FAIL", "mode": mode, "expected": ref_ids.tolist(), "got": got_ids.tolist()}
        # Exact tie ordering check: +1 ULP (20) first, then ascending tie IDs 3, 7, 11
        if ref_ids.tolist() != [20, 3, 7, 11]:
            return {"status": "FAIL", "reason": f"unexpected ref order {ref_ids.tolist()}"}
    return {"status": "PASS", "verified_order": ref_ids.tolist()}


def run_nc2_kill_switch(idx: ExactMaxSimIndex, q: np.ndarray) -> dict:
    """NC2: Zeroing error radii MUST trigger bound_violations > 0 (proves verifier non-vacuous)."""
    _, lb0, ub0 = idx.screen(q, zero_radius_nc2=True)
    all_ids = np.arange(idx.n_docs, dtype=np.int64)
    s64 = exact_fp64_subset(q, idx.doc_tokens_fp32, idx.doc_offsets, all_ids)
    viol = int(np.sum(ub0 < s64)) + int(np.sum(lb0 > s64))
    return {"status": "PASS" if viol > 0 else "FAIL", "zero_radius_violations_detected": viol, "n_docs": idx.n_docs}


def run_synthetic_suite(n_docs: int = 512, n_queries: int = 16, k: int = 10) -> dict:
    """Synthetic end-to-end exactness & performance self-test (odd Lq, d=37/96/128, NC1-NC4)."""
    nc1 = run_nc1_adversarial()
    if nc1["status"] != "PASS":
        return {"verdict": "FAIL", "NC1": nc1}

    rng = np.random.default_rng(20261218)
    checks = []
    nc2_res = None

    for d in (37, 96, 128):
        lens = rng.integers(12, 28, size=n_docs)
        off = np.zeros(n_docs + 1, dtype=np.int64)
        off[1:] = np.cumsum(lens)
        p = rng.standard_normal((int(off[-1]), d)).astype(np.float32)
        p /= np.linalg.norm(p, axis=1, keepdims=True)

        # Plant top-k near-matches so elimination is realistic
        queries = []
        for qi in range(n_queries):
            lq = 32 if (qi % 2 == 0) else int(rng.integers(5, 29))  # mix padded + odd unpadded Lq
            q = rng.standard_normal((lq, d)).astype(np.float32)
            # Mix with a random doc's tokens to create realistic score separation
            tgt = int(rng.integers(0, n_docs))
            s0, s1 = int(off[tgt]), int(off[tgt + 1])
            for a in range(min(lq, s1 - s0)):
                q[a] = 0.85 * p[s0 + a] + 0.15 * q[a]
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            queries.append(q)

        for mode in ("int16xint8", "int8xint8"):
            idx = ExactMaxSimIndex.pack(p, off, mode=mode)
            if d == 128 and mode == "int16xint8":
                nc2_res = run_nc2_kill_switch(idx, queries[0])
                if nc2_res["status"] != "PASS":
                    return {"verdict": "FAIL", "NC1": nc1, "NC2": nc2_res}

            diffs = 0
            viols = 0
            prunes = []
            t_b0 = 0.0
            t_arm = 0.0
            for q in queries:
                t0 = time.perf_counter()
                ref_s32 = brute_force_fp32_maxsim(q, p, off)
                ref_ids, _, _ = canonical_topk(ref_s32, q, p, off, k=k)
                t_b0 += time.perf_counter() - t0

                t0 = time.perf_counter()
                got_ids, _, st = idx.search(q, k=k)
                t_arm += time.perf_counter() - t0
                prunes.append(st["prune_frac"])
                if not np.array_equal(got_ids, ref_ids):
                    diffs += 1
                # Full pointwise bound audit on first query
                if q is queries[0]:
                    _, lb, ub = idx.screen(q)
                    s64 = exact_fp64_subset(q, p, off, np.arange(n_docs, dtype=np.int64))
                    viols += int(np.sum(ub < s64)) + int(np.sum(lb > s64))

            checks.append({
                "d": d,
                "mode": mode,
                "n_queries": n_queries,
                "bound_violations": viols,
                "bitwise_topk_diffs": diffs,
                "mean_prune_frac": round(float(np.mean(prunes)), 4),
                "speedup_vs_b0": round(t_b0 / max(t_arm, 1e-9), 3),
                "pack_ms": round(idx.pack_ms, 2),
            })
            if diffs > 0 or viols > 0:
                return {"verdict": "FAIL", "NC1": nc1, "NC2": nc2_res, "checks": checks}

    return {
        "verdict": "PASS",
        "backend": get_backend_info(),
        "NC1": nc1,
        "NC2": nc2_res,
        "checks": checks,
    }


def run_cache_verify(cache_dir: Path, n_queries: int, k: int, mode: str) -> dict:
    """Verify exactness on a pre-encoded offline .npy cache directory."""
    nc1 = run_nc1_adversarial()
    if nc1["status"] != "PASS":
        return {"verdict": "FAIL", "NC1": nc1}
    p = np.load(cache_dir / "doc_tokens_fp32.npy")
    off = np.load(cache_dir / "doc_offsets.npy")
    qs = np.load(cache_dir / "query_tokens_fp32.npy")[:n_queries]
    idx = ExactMaxSimIndex.pack(p, off, mode=mode)
    nc2 = run_nc2_kill_switch(idx, qs[0])
    if nc2["status"] != "PASS":
        return {"verdict": "FAIL", "NC1": nc1, "NC2": nc2}
    diffs = 0
    prunes = []
    t_b0 = 0.0
    t_arm = 0.0
    for qi in range(len(qs)):
        q = qs[qi]
        t0 = time.perf_counter()
        ref_s32 = brute_force_fp32_maxsim(q, p, off)
        ref_ids, _, _ = canonical_topk(ref_s32, q, p, off, k=k)
        t_b0 += time.perf_counter() - t0

        t0 = time.perf_counter()
        got_ids, _, st = idx.search(q, k=k)
        t_arm += time.perf_counter() - t0
        prunes.append(st["prune_frac"])
        if not np.array_equal(got_ids, ref_ids):
            diffs += 1
    return {
        "verdict": "PASS" if diffs == 0 else "FAIL",
        "cache": str(cache_dir),
        "mode": mode,
        "n_queries": len(qs),
        "k": k,
        "bitwise_topk_diffs": diffs,
        "mean_prune_frac": round(float(np.mean(prunes)), 4),
        "speedup_vs_b0": round(t_b0 / max(t_arm, 1e-9), 3),
        "pack_ms": round(idx.pack_ms, 2),
        "NC1": nc1,
        "NC2": nc2,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="certmaxsim NC1-NC4 & exactness verifier")
    ap.add_argument("--cache", type=Path, default=None, help="Optional pre-encoded .npy cache directory")
    ap.add_argument("--n-queries", type=int, default=16)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--mode", choices=("int16xint8", "int8xint8"), default="int16xint8")
    args = ap.parse_args(argv)
    if args.cache is not None:
        res = run_cache_verify(args.cache, args.n_queries, args.k, args.mode)
    else:
        res = run_synthetic_suite(n_queries=args.n_queries, k=args.k)
    print(json.dumps(res, indent=2))
    return 0 if res.get("verdict") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
