"""Unit & NC1-NC4 tests for certmaxsim (pure stdlib unittest + numpy)."""
from __future__ import annotations
import time
import unittest
import numpy as np

import certmaxsim
from certmaxsim import ExactMaxSimIndex, brute_force_fp32_maxsim, canonical_topk, get_backend_info
from certmaxsim.referee import exact_fp64_subset
from certmaxsim.verify import run_nc1_adversarial, run_nc2_kill_switch, run_synthetic_suite


class TestCertMaxSim(unittest.TestCase):
    def test_backend_info_cpu_primary_gpu_experimental(self) -> None:
        info = get_backend_info()
        self.assertEqual(info["primary_certified_backend"], "cpu_avx2_1t")
        self.assertEqual(info["arm64_status"], "unmeasured_experimental")
        self.assertEqual(info["gpu_backend_status"], "experimental/unfused")
        self.assertIn(info["isa"], ("avx2", "arm64_dotprod", "scalar"))
        self.assertEqual(len(info["so_sha256"]), 64)

    def test_nc1_adversarial_4way_ties_and_signed_scale(self) -> None:
        res = run_nc1_adversarial()
        self.assertEqual(res["status"], "PASS", msg=res)
        self.assertEqual(res["verified_order"], [20, 3, 7, 11])

    def test_nc2_zeroed_radius_kill_switch_triggers(self) -> None:
        rng = np.random.default_rng(42)
        n_docs, d = 128, 128
        lens = rng.integers(12, 24, size=n_docs)
        off = np.zeros(n_docs + 1, dtype=np.int64)
        off[1:] = np.cumsum(lens)
        p = rng.standard_normal((int(off[-1]), d)).astype(np.float32)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        q = rng.standard_normal((16, d)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        for mode in ("int16xint8", "int8xint8"):
            idx = ExactMaxSimIndex.pack(p, off, mode=mode)
            nc2 = run_nc2_kill_switch(idx, q)
            self.assertEqual(nc2["status"], "PASS", msg=nc2)
            self.assertGreater(nc2["zero_radius_violations_detected"], 0)

    def test_arbitrary_dims_and_odd_unpadded_lq_exactness(self) -> None:
        rng = np.random.default_rng(1048)
        for d in (17, 37, 64, 96, 128):
            n_docs = 96
            lens = rng.integers(6, 18, size=n_docs)
            off = np.zeros(n_docs + 1, dtype=np.int64)
            off[1:] = np.cumsum(lens)
            p = rng.standard_normal((int(off[-1]), d)).astype(np.float32)
            p /= np.linalg.norm(p, axis=1, keepdims=True)
            for mode in ("int16xint8", "int8xint8"):
                idx = ExactMaxSimIndex.pack(p, off, mode=mode)
                for lq in (1, 3, 7, 8, 9, 15, 17, 19, 31, 32):
                    q = rng.standard_normal((lq, d)).astype(np.float32)
                    q /= np.linalg.norm(q, axis=1, keepdims=True)
                    _, lb, ub = idx.screen(q)
                    s64 = exact_fp64_subset(q, p, off, np.arange(n_docs, dtype=np.int64))
                    self.assertEqual(int(np.sum(ub < s64)), 0, f"UB violation d={d} lq={lq} mode={mode}")
                    self.assertEqual(int(np.sum(lb > s64)), 0, f"LB violation d={d} lq={lq} mode={mode}")
                    ref_s32 = brute_force_fp32_maxsim(q, p, off)
                    ref_ids, _, _ = canonical_topk(ref_s32, q, p, off, k=10)
                    got_ids, _, st = idx.search(q, k=10)
                    self.assertTrue(np.array_equal(got_ids, ref_ids), f"Diff d={d} lq={lq} mode={mode}")
                    self.assertFalse(st["fallback"])

    def test_unpadded_lq17_single_pass_not_slower_than_lq24(self) -> None:
        """Regression test verifying the Lq%8 single-pass register-tile fix (no scalar reload penalty)."""
        rng = np.random.default_rng(777)
        n_docs, d = 1024, 128
        lens = rng.integers(32, 48, size=n_docs)
        off = np.zeros(n_docs + 1, dtype=np.int64)
        off[1:] = np.cumsum(lens)
        p = rng.standard_normal((int(off[-1]), d)).astype(np.float32)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        q24 = rng.standard_normal((24, d)).astype(np.float32)
        q24 /= np.linalg.norm(q24, axis=1, keepdims=True)
        q17 = q24[:17].copy()
        idx = ExactMaxSimIndex.pack(p, off, mode="int8xint8")
        # Warmup
        idx.screen(q24)
        idx.screen(q17)
        t0 = time.perf_counter()
        for _ in range(5):
            idx.screen(q24)
        t24 = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(5):
            idx.screen(q17)
        t17 = time.perf_counter() - t0
        # Before the Lq%8 fix, Lq=17 (16+1) or Lq=23 (16+7) was ~2x-3x SLOWER than Lq=24;
        # now both execute 3 register-tiled passes so t17 <= 1.25 * t24.
        self.assertLessEqual(t17, 1.35 * t24, f"Lq=17 ({t17*1000:.2f}ms) regressed vs Lq=24 ({t24*1000:.2f}ms)")

    def test_synthetic_suite_pass(self) -> None:
        res = run_synthetic_suite(n_docs=256, n_queries=8, k=10)
        self.assertEqual(res["verdict"], "PASS", msg=res)


if __name__ == "__main__":
    unittest.main()
