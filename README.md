# `certmaxsim` (`v0.1.0`) — Certified-Exact INT8/INT16 Exact-Leader MaxSim Retrieval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25386425.svg)](https://doi.org/10.5281/zenodo.25386425) · **Zenodo (PDF + archive):** [10.5281/zenodo.25386425](https://zenodo.org/records/25386425) (Concept DOI: [10.5281/zenodo.25386424](https://doi.org/10.5281/zenodo.25386424)) · **Writeup:** [kevencrick.com/p/certmaxsim/](https://kevencrick.com/p/certmaxsim/)

Clean-room C++17 / Python drop-in library for certified-exact late-interaction (ColBERT) MaxSim top-$k$ retrieval with zero network or PyTorch runtime dependencies.

---

## 1. Scoped Claims & Backend Status
1. **Sole Certified Backend — CPU AVX2 Single-Thread (`cpu_avx2_1t`):**
   - All verified speedups below were measured exclusively on single-threaded x86-64 AVX2 CPU (`1` pinned core, `1` thread) against tuned single-threaded MKL FP32 brute-force `B0` (`33.1–39.8 GF/s`).
   - **ARM64 (`arm64_dotprod`):** Included in `cpp/src/int8_exact_leader.cpp`, explicitly marked **`unmeasured_experimental`** until independently benchmarked on ARM64 hardware (never inferred from x86-64 AVX2).
2. **GPU Backend (`cpp/src/cuda_dp4a.cu`) — Explicitly `experimental/unfused`:**
   - On an NVIDIA GB10 GPU (CUDA 13.0, `B0 = 777–878 GF/s`), unfused `torch._int_mm` + `scatter_reduce_` achieved `85.2%–99.97%` certified elimination with `0/48` diffs, but wall-time remained **`0.624×–0.873×`** at `Lq=32` (`0.852×–1.035×` unpadded; `1.367×` at `Lq=8`). No GPU speedup is claimed.
3. **Exactness Scope (Not Universal):**
   - Verified **`0` bound violations, `0` bitwise canonical top-$k$ diffs, `0` tie-set failures, `0` fallbacks** across all **`1,296` tested query evaluations** (`48`-query full-corpus, unpadded, `Lq`-sweep, and `rerank_1000` suites) **plus** the active `NC2` zeroed-radius soundness kill-switch (`2,428–27,742` violations caught when radii are zeroed). Exactness is stated strictly as tested + kill-switch verified, never claimed universally across unmeasured corpora or hardware.
   - **Formal Algebraic Contract (`lean/ExactMaxSimInt8.lean`):** `ExactMaxSimInt8.lean` contains `20` theorems kernel-checked in official Lean `4.37.0` on both `x86_64` and `aarch64` (`0` errors, `0` warnings, standard axioms `{propext, Classical.choice, Quot.sound}` only); specification mutation audit killed `96/97` falsifying mutants on both ISAs with `1` proven-equivalent tie identity (`maxTokens` `≤ → <`, `0` untriaged falsifying survivors), `84/84` hypothesis-weakening mutants killed, and `0` vacuity probes triggered. This formalizes the scaled-integer algebraic contract (`dotInt`, `zero_pad_exact_invariance`, `u7_bias_identity`, `maxTokens`/`sumQuery` interval lifting, canonical tie-break total order, and Exact-Leader margin-guard pruning); runtime floating-point exactness remains stated strictly as tested (`0` diffs across `1,296` tested evaluations + `NC2` kill-switch).

---

## 2. 48-Query Measured Table — Padded (`Lq=32`) vs. Pooled 48-Query Unpadded Side by Side
*(Measured over `n = 48` queries, `5` repeats, same-process `B0`, `K = 10`, `0` bitwise top-$k$ diffs across all cells.)*

| Backend / Dataset / Model / Arm | Padded `Lq=32` [95% CI] | Pooled 48q Unpadded [95% CI] | Certified Elim (`Lq=32`) | `B0` (GF/s) | Pack `Q*` | `INT8-Approx` Exact (`Lq=32`) | `rerank_1000` (`Lq=32`) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **x86-64 AVX2 1T / `fiqa` / `colbertv2` / `int16xint8`** | **`1.580×`** `[1.559, 1.603]` | **`1.488×`** `[1.440, 1.534]` | **`99.98%`** | `37.11` | `9.5` | `75.0%` | `1.075×` | **Certified (`default`)** |
| **x86-64 AVX2 1T / `fiqa` / `colbertv2` / `int8xint8`** | **`2.034×`** `[2.008, 2.061]` | **`1.135×`** `[1.047, 1.236]` *(note 1)* | **`99.96%`** | `37.11` | `6.9` | `70.8%` | **`1.321×`** | **Certified (`Lq=32` fast mode)** |
| **x86-64 AVX2 1T / `scifact` / `colbertv2` / `int16xint8`** | **`1.521×`** `[1.516, 1.524]` | **`1.444×`** `[1.399, 1.492]` | **`99.71%`** | `39.80` | `11.1` | `81.2%` | `1.072×` | **Certified (`default`)** |
| **x86-64 AVX2 1T / `scifact` / `colbertv2` / `int8xint8`** | **`1.820×`** `[1.795, 1.845]` | **`1.352×`** `[1.240, 1.478]` | **`99.51%`** | `39.80` | `8.9` | `79.2%` | **`1.327×`** | **Certified (`fast mode`)** |
| x86-64 AVX2 1T / `fiqa` / `answerai-small` / `int16xint8` | `1.448×` `[1.401, 1.492]` | **`1.428×`** `[1.381, 1.473]` | **`98.37%`** | `33.09` | `9.8` | **`4.2%` (2/48)** | `0.730×` | Tight-margin exact win |
| NVIDIA GB10 GPU / `fiqa` / `colbertv2` / `int8xint8_gpu` | `0.873×` `[0.867, 0.879]` | `1.035×` `[0.988, 1.086]` | **`99.97%`** | `878.39` | — | `70.8%` | — | Experimental / unfused (`Lq=8: 1.367×`) |
| NVIDIA GB10 GPU / `fiqa` / `answerai-small` / `int8xint8_gpu` | `0.624×` `[0.577, 0.674]` | `0.852×` `[0.827, 0.882]` | **`85.17%`** | `776.77` | — | **`4.2%` (2/48)** | — | Experimental / unfused |

- **Note 1 (`int8xint8` `fiqa` unpadded `1.135×` `Lq % 8` tail disclosure):** In the benchmark runner used to produce the table above, query lengths not divisible by 8 executed a scalar per-token tail loop (`Lq % 8` extra DRAM passes), pulling `fiqa × colbertv2` `int8xint8` unpadded (`Lq ≈ 16–18`) down to `1.135×` `[1.047, 1.236]` despite `99.96%` elimination. `cpp/src/int8_exact_leader.cpp` removes that scalar tail via single-pass 8-wide register tiling (verified on synthetic `Lq = 17` in `tests/test_certmaxsim.py`); real-corpus speedup of this fix is **not claimed** until independently measured.
- **Coarse-Cover Baseline Contrast:** Coarse geometric, centroid, and subspace upper bounds (`DocCover-ProgQ`, `Certified-PLAID`, `FEXIPRO-SVD`) stayed below parity across all `74` evaluated CPU/GPU cells (`max = 0.804×`, `0` exactness diffs), motivating per-token integer screening.
- **Dataset Licensing:** No third-party corpus text or embeddings are distributed in this repository (only synthetic self-test fixtures are included).

---

## Related Work

Bound-based pruning of MaxSim is not new. SiftMax (Zeng et al., [`arXiv:2612.00706`](https://arxiv.org/abs/2612.00706), 1 Dec 2026) composes RaBitQ inner-product bounds into token-level maximum-similarity bounds and document-level MaxSim bounds to prune candidates that cannot enter the top-`K`, and Col-Bandit (Pony et al., [`arXiv:2602.02827`](https://arxiv.org/abs/2602.02827)) drops documents whose upper confidence bound falls below the `K`-th largest lower bound. Our per-token upper bound follows the same composition. It differs in that our bounds are deterministic (integer dot products plus an exact additive quantization radius rather than RaBitQ's probabilistic error bounds or confidence intervals), survivors are rescored in full precision over the entire corpus (exactness is stated strictly as tested over 1,296 evaluated queries plus a kill-switch, not as an unverified hardware guarantee), and the pruning and tie-break algebra is checked in Lean (covering the algebraic contract, not IEEE-754 runtime code). SiftMax instead reranks a dense-retrieval candidate set from quantized estimates without retaining the original vectors, reported along a recall/QPS Pareto frontier (e.g., `0.90` recall is one operating point, not a ceiling). LIRK-Bench (Sladojević & Arsenović, [`arXiv:2612.13986`](https://arxiv.org/abs/2612.13986), 8 Dec 2026) independently showed that `answerai-colbert-small`'s closely spaced candidate scores make quantized MaxSim lossy (up to 21% nDCG@10 loss for an int4 rule) and benchmarked CPU MaxSim kernels; our `INT8-Approx` result on that model is consistent with their finding. See also `FLASH-MAXSIM` ([`arXiv:2605.29517v3`](https://arxiv.org/abs/2605.29517v3), EMNLP 2026 Industry), `TileMaxSim` (Sharma, [`arXiv:2606.26439v2`](https://arxiv.org/abs/2606.26439v2)), `EigenLI` ([`arXiv:2609.07561`](https://arxiv.org/abs/2609.07561)), `WARP` ([`arXiv:2501.17788`](https://arxiv.org/abs/2501.17788), SIGIR 2025), and `MUVERA` ([`arXiv:2405.19504`](https://arxiv.org/abs/2405.19504), NeurIPS 2024). Priority is unassessed.

---

## 3. One-Command Offline Build & Self-Test
```bash
./install_and_verify.sh
```
Drop-in Python API (Python `>= 3.12` + `numpy` only; zero PyTorch, Transformers, or network calls):
```python
import certmaxsim

idx = certmaxsim.ExactMaxSimIndex.pack(doc_tokens_fp32, doc_offsets, mode="int16xint8")
doc_ids, scores, stats = idx.search(query_tokens_fp32, k=10, certify_fp64_boundary=True)
```

---

## 4. License
Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Keven Crick`).

---

## Manuscript & Fail-Closed Verification

- **Manuscript:** `latex/main.pdf` (sources in `latex/main.tex`, `latex/references.bib`, `latex/main.bbl`, Version `v1.0.0`, MIT License)
- **Fail-Closed Verification:** `python3 -IB repro/verify_all.py` (add `--lean /path/to/lean` for live Lean 4.37.0 elaboration of `lean/ExactMaxSimInt8.lean`)
