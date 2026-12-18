/-!
  Pure-Core Lean 4.37.0 Soundness Proof for Certified-Exact INT8/INT16 MaxSim Retrieval
  (`certmaxsim`).

  Formalizes over exact scaled integers (`Int`):
  1. Exact inner-product zero-pad invariance (`zero_pad_exact_invariance`, formalizing
     `k = 96 -> 128` alignment).
  2. Saturation-free AVX2 `u7 = i7 + 64` dot-product bias identity (`u7_bias_identity`).
  3. Per-token quantized interval lifting through document max-dot (`maxTokens_interval_sound`,
     `maxTokens_upper_sound`, `maxTokens_lower_sound`).
  4. Query-token sum lifting (`sumQuery_interval_sound`, `sumQuery_upper_sound`,
     `sumQuery_lower_sound`).
  5. Strict total order of canonical `(score desc, doc_id asc)` tie-breaking (`canonBeats_*`).
  6. Exact-Leader pruning soundness under finite-precision FP32 rounding slack `tau`
     (`exact_leader_margin_guard_sound`, `exact_leader_topk_sound`,
      `maxsim_int8_exact_leader_end_to_end`, `maxsim_int8_lower_seed_sound`).

  Zero Mathlib imports; zero `sorry`/`admit`/`axiom`/`native_decide`/`unsafe`/`partial`/`opaque`.
-/

namespace ExactMaxSimInt8

/-! ## 1. Exact Integer Inner Products, Zero-Padding & u7 Bias Identity -/

def dotInt : Nat → (Nat → Int) → (Nat → Int) → Int
  | 0, _, _ => 0
  | d + 1, q, p => dotInt d q p + q d * p d

def sumInt : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | d + 1, p => sumInt d p + p d

/-- Value anchor for `dotInt` (kills M9 base `0 -> 1` perturbation):
    inner product with the zero vector is identically `0`. -/
theorem dotInt_zero_left (d : Nat) (p : Nat → Int) :
    dotInt d (fun _ => 0) p = 0 := by
  induction d with
  | zero => rfl
  | succ k ih =>
    simp only [dotInt]
    have h0 : (0 : Int) * p k = 0 := Int.zero_mul (p k)
    omega

theorem dotInt_congr (d : Nat) (q1 p1 q2 p2 : Nat → Int)
    (hq : ∀ c : Nat, c < d → q1 c = q2 c)
    (hp : ∀ c : Nat, c < d → p1 c = p2 c) :
    dotInt d q1 p1 = dotInt d q2 p2 := by
  induction d with
  | zero => rfl
  | succ k ih =>
    simp only [dotInt]
    have ih' := ih
      (fun c hc => hq c (Nat.lt_trans hc (Nat.lt_succ_self k)))
      (fun c hc => hp c (Nat.lt_trans hc (Nat.lt_succ_self k)))
    have hqk := hq k (Nat.lt_succ_self k)
    have hpk := hp k (Nat.lt_succ_self k)
    rw [ih', hqk, hpk]

/-- Zero-padding coordinates `d .. d + pad - 1` (e.g., `k = 96 -> 128` alignment)
    preserves every exact integer dot product identically. -/
theorem zero_pad_exact_invariance (d pad : Nat) (q p qp pp : Nat → Int)
    (hq : ∀ c : Nat, c < d → qp c = q c)
    (hp : ∀ c : Nat, c < d → pp c = p c)
    (hzero : ∀ c : Nat, d ≤ c → c < d + pad → qp c = 0 ∨ pp c = 0) :
    dotInt (d + pad) qp pp = dotInt d q p := by
  induction pad with
  | zero =>
    exact dotInt_congr d qp pp q p hq hp
  | succ k ih =>
    have hprev := ih (fun c hc1 hc2 => hzero c hc1 (Nat.lt_trans hc2 (Nat.lt_succ_self (d + k))))
    have hlast := hzero (d + k) (Nat.le_add_right d k) (Nat.lt_succ_self (d + k))
    have hstep : dotInt (d + (k + 1)) qp pp = dotInt (d + k) qp pp + qp (d + k) * pp (d + k) := rfl
    rw [hstep, hprev]
    rcases hlast with hq0 | hp0
    · rw [hq0]; simp
    · rw [hp0]; simp

/-- AVX2 `_mm256_maddubs_epi16` shift-by-64 identity:
    `dot(q + 64, p) - 64 * sum(p) = dot(q, p)` for arbitrary dimension `d`. -/
theorem u7_bias_identity (d : Nat) (q p : Nat → Int) :
    dotInt d (fun c => q c + 64) p - 64 * sumInt d p = dotInt d q p := by
  induction d with
  | zero => simp [dotInt, sumInt]
  | succ k ih =>
    simp only [dotInt, sumInt]
    have h1 : (q k + 64) * p k = q k * p k + 64 * p k := Int.add_mul (q k) 64 (p k)
    have h2 : 64 * (sumInt k p + p k) = 64 * sumInt k p + 64 * p k := Int.mul_add 64 (sumInt k p) (p k)
    omega

/-! ## 2. Per-Token Max & Query-Token Sum Interval Lifting -/

def maxTokens (f : Nat → Int) : Nat → Int
  | 0 => f 0
  | n + 1 => if maxTokens f n ≤ f (n + 1) then f (n + 1) else maxTokens f n

theorem maxTokens_upper_sound (n : Nat) (s m : Nat → Int) (e : Int)
    (hub : ∀ b : Nat, b ≤ n → s b ≤ m b + e) :
    maxTokens s n ≤ maxTokens m n + e := by
  induction n with
  | zero =>
    simpa [maxTokens] using hub 0 (Nat.le_refl 0)
  | succ k ih =>
    have ih' := ih (fun b hbk => hub b (Nat.le_trans hbk (Nat.le_succ k)))
    have hlast := hub (k + 1) (Nat.le_refl (k + 1))
    simp only [maxTokens]
    split <;> split <;> omega

theorem maxTokens_lower_sound (n : Nat) (s m : Nat → Int) (e : Int)
    (hlb : ∀ b : Nat, b ≤ n → m b - e ≤ s b) :
    maxTokens m n - e ≤ maxTokens s n := by
  induction n with
  | zero =>
    simpa [maxTokens] using hlb 0 (Nat.le_refl 0)
  | succ k ih =>
    have ih' := ih (fun b hbk => hlb b (Nat.le_trans hbk (Nat.le_succ k)))
    have hlast := hlb (k + 1) (Nat.le_refl (k + 1))
    simp only [maxTokens]
    split <;> split <;> omega

theorem maxTokens_interval_sound (n : Nat) (s m : Nat → Int) (e : Int)
    (hb : ∀ b : Nat, b ≤ n → m b - e ≤ s b ∧ s b ≤ m b + e) :
    maxTokens m n - e ≤ maxTokens s n ∧ maxTokens s n ≤ maxTokens m n + e :=
  ⟨maxTokens_lower_sound n s m e (fun b h => (hb b h).1),
   maxTokens_upper_sound n s m e (fun b h => (hb b h).2)⟩

def sumQuery (f : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => sumQuery f k + f k

/-- Value anchors for `sumQuery` (kill M7 `const_0` and M9 base `0 -> 1` perturbations). -/
theorem sumQuery_zero (f : Nat → Int) : sumQuery f 0 = 0 := rfl

theorem sumQuery_singleton (f : Nat → Int) : sumQuery f 1 = f 0 := by
  simp only [sumQuery]
  omega

theorem sumQuery_upper_sound (Lq : Nat) (S U : Nat → Int)
    (hub : ∀ a : Nat, a < Lq → S a ≤ U a) :
    sumQuery S Lq ≤ sumQuery U Lq := by
  induction Lq with
  | zero => simp [sumQuery]
  | succ k ih =>
    have ih' := ih (fun a hak => hub a (Nat.lt_trans hak (Nat.lt_succ_self k)))
    have hlast := hub k (Nat.lt_succ_self k)
    simp only [sumQuery]
    omega

theorem sumQuery_lower_sound (Lq : Nat) (L S : Nat → Int)
    (hlb : ∀ a : Nat, a < Lq → L a ≤ S a) :
    sumQuery L Lq ≤ sumQuery S Lq := by
  induction Lq with
  | zero => simp [sumQuery]
  | succ k ih =>
    have ih' := ih (fun a hak => hlb a (Nat.lt_trans hak (Nat.lt_succ_self k)))
    have hlast := hlb k (Nat.lt_succ_self k)
    simp only [sumQuery]
    omega

theorem sumQuery_interval_sound (Lq : Nat) (L S U : Nat → Int)
    (hb : ∀ a : Nat, a < Lq → L a ≤ S a ∧ S a ≤ U a) :
    sumQuery L Lq ≤ sumQuery S Lq ∧ sumQuery S Lq ≤ sumQuery U Lq :=
  ⟨sumQuery_lower_sound Lq L S (fun a h => (hb a h).1),
   sumQuery_upper_sound Lq S U (fun a h => (hb a h).2)⟩

/-! ## 3. Canonical Tie-Break Total Order & Exact-Leader Margin-Guard Soundness -/

def canonBeats (s1 id1 s2 id2 : Int) : Prop :=
  s1 > s2 ∨ (s1 = s2 ∧ id1 < id2)

theorem canonBeats_irrefl (s id : Int) : ¬ canonBeats s id s id := by
  unfold canonBeats
  omega

theorem canonBeats_asymm (s1 id1 s2 id2 : Int)
    (h : canonBeats s1 id1 s2 id2) : ¬ canonBeats s2 id2 s1 id1 := by
  unfold canonBeats at *
  omega

theorem canonBeats_trans (s1 id1 s2 id2 s3 id3 : Int)
    (h12 : canonBeats s1 id1 s2 id2)
    (h23 : canonBeats s2 id2 s3 id3) :
    canonBeats s1 id1 s3 id3 := by
  unfold canonBeats at *
  omega

theorem canonBeats_total (s1 id1 s2 id2 : Int) (hne : id1 ≠ id2) :
    canonBeats s1 id1 s2 id2 ∨ canonBeats s2 id2 s1 id1 := by
  unfold canonBeats
  omega

/-- Finite-precision FP32 margin-guard soundness:
    If leader `l` satisfies `g <= s32_l <= s64_l + tau` and candidate `x` satisfies
    `s64_x <= U_x < g - tau`, then leader `l` strictly beats `x` in exact FP64 canonical
    order regardless of `doc_id`. -/
theorem exact_leader_margin_guard_sound
    (s64_l s32_l g tau U_x s64_x id_l id_x : Int)
    (hfp : s32_l ≤ s64_l + tau)
    (hlead : g ≤ s32_l)
    (hbound : s64_x ≤ U_x)
    (hprune : U_x < g - tau) :
    canonBeats s64_l id_l s64_x id_x := by
  unfold canonBeats
  omega

/-- Top-`k` Exact-Leader pruning soundness: any pruned document `x` with `s64_x <= U_x < g - tau`
    is strictly beaten by all `k` leaders, so pruning `x` preserves exact canonical top-`k`. -/
theorem exact_leader_topk_sound {k : Nat}
    (leader_s64 leader_s32 leader_id : Fin k → Int)
    (g tau U_x s64_x id_x : Int)
    (hfp : ∀ i : Fin k, leader_s32 i ≤ leader_s64 i + tau)
    (hlead : ∀ i : Fin k, g ≤ leader_s32 i)
    (hbound : s64_x ≤ U_x)
    (hprune : U_x < g - tau) :
    ∀ i : Fin k, canonBeats (leader_s64 i) (leader_id i) s64_x id_x := by
  intro i
  exact exact_leader_margin_guard_sound
    (leader_s64 i) (leader_s32 i) g tau U_x s64_x (leader_id i) id_x
    (hfp i) (hlead i) hbound hprune

/-- End-to-end Exact-Leader pruning certificate from per-token upper bounds. -/
theorem maxsim_int8_exact_leader_end_to_end {k : Nat}
    (Lq n_tok_x : Nat)
    (s_tok m_tok : Nat → Nat → Int)
    (err_q : Nat → Int)
    (leader_s64 leader_s32 leader_id : Fin k → Int)
    (g tau id_x : Int)
    (hub : ∀ a : Nat, a < Lq → ∀ b : Nat, b ≤ n_tok_x → s_tok a b ≤ m_tok a b + err_q a)
    (hfp : ∀ i : Fin k, leader_s32 i ≤ leader_s64 i + tau)
    (hlead : ∀ i : Fin k, g ≤ leader_s32 i)
    (hprune : sumQuery (fun a => maxTokens (m_tok a) n_tok_x + err_q a) Lq < g - tau) :
    ∀ i : Fin k,
      canonBeats (leader_s64 i) (leader_id i)
        (sumQuery (fun a => maxTokens (s_tok a) n_tok_x) Lq) id_x := by
  have hsum := sumQuery_upper_sound Lq
    (fun a => maxTokens (s_tok a) n_tok_x)
    (fun a => maxTokens (m_tok a) n_tok_x + err_q a)
    (fun a ha => maxTokens_upper_sound n_tok_x (s_tok a) (m_tok a) (err_q a) (hub a ha))
  exact exact_leader_topk_sound leader_s64 leader_s32 leader_id g tau
    (sumQuery (fun a => maxTokens (m_tok a) n_tok_x + err_q a) Lq)
    (sumQuery (fun a => maxTokens (s_tok a) n_tok_x) Lq)
    id_x hfp hlead hsum hprune

/-- Companion lower-bound seeding soundness (`g_lb` from Stage-1 lower bounds):
    if `k` leaders have Stage-1 lower bound `>= g_lb`, their exact MaxSim scores are `>= g_lb`. -/
theorem maxsim_int8_lower_seed_sound {k : Nat}
    (Lq : Nat)
    (n_tok : Fin k → Nat)
    (s_tok m_tok : Fin k → Nat → Nat → Int)
    (err_q : Nat → Int)
    (g_lb : Int)
    (hlb : ∀ i : Fin k, ∀ a : Nat, a < Lq → ∀ b : Nat, b ≤ n_tok i →
      m_tok i a b - err_q a ≤ s_tok i a b)
    (hseed : ∀ i : Fin k, g_lb ≤ sumQuery (fun a => maxTokens (m_tok i a) (n_tok i) - err_q a) Lq) :
    ∀ i : Fin k, g_lb ≤ sumQuery (fun a => maxTokens (s_tok i a) (n_tok i)) Lq := by
  intro i
  have hsum := sumQuery_lower_sound Lq
    (fun a => maxTokens (m_tok i a) (n_tok i) - err_q a)
    (fun a => maxTokens (s_tok i a) (n_tok i))
    (fun a ha => maxTokens_lower_sound (n_tok i) (s_tok i a) (m_tok i a) (err_q a) (hlb i a ha))
  exact Int.le_trans (hseed i) hsum

end ExactMaxSimInt8

#print axioms ExactMaxSimInt8.dotInt_zero_left
#print axioms ExactMaxSimInt8.dotInt_congr
#print axioms ExactMaxSimInt8.zero_pad_exact_invariance
#print axioms ExactMaxSimInt8.u7_bias_identity
#print axioms ExactMaxSimInt8.maxTokens_upper_sound
#print axioms ExactMaxSimInt8.maxTokens_lower_sound
#print axioms ExactMaxSimInt8.maxTokens_interval_sound
#print axioms ExactMaxSimInt8.sumQuery_zero
#print axioms ExactMaxSimInt8.sumQuery_singleton
#print axioms ExactMaxSimInt8.sumQuery_upper_sound
#print axioms ExactMaxSimInt8.sumQuery_lower_sound
#print axioms ExactMaxSimInt8.sumQuery_interval_sound
#print axioms ExactMaxSimInt8.canonBeats_irrefl
#print axioms ExactMaxSimInt8.canonBeats_asymm
#print axioms ExactMaxSimInt8.canonBeats_trans
#print axioms ExactMaxSimInt8.canonBeats_total
#print axioms ExactMaxSimInt8.exact_leader_margin_guard_sound
#print axioms ExactMaxSimInt8.exact_leader_topk_sound
#print axioms ExactMaxSimInt8.maxsim_int8_exact_leader_end_to_end
#print axioms ExactMaxSimInt8.maxsim_int8_lower_seed_sound
