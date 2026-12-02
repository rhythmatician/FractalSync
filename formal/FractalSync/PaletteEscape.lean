import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Nat.Find
import Mathlib.Order.Filter.Finite
import Mathlib.Tactic.Linarith

/-!
# Finite Julia escape branches for palette research (#315)

The pair `(c,z)` contains the quadratic parameter and initial sample. The
finite-cap selector uses the first strictly escaping positive iterate. Zero
means unresolved within the cap, not membership of the filled Julia set.
Smoothness is local to strict stopping strata; no infinite escape-potential,
IEEE arithmetic or full-shader correspondence is claimed.
-/

namespace FractalSync.PaletteEscape

open Filter Topology

/-- The actual finite quadratic orbit, jointly in parameter and initial point. -/
noncomputable def orbit : ℕ → ℂ × ℂ → ℂ
  | 0, p => p.2
  | n + 1, p => orbit n p ^ 2 + p.1

/-- First positive bailout within a finite budget; zero denotes unresolved. -/
noncomputable def firstEscape (R : ℝ) (cap : ℕ) (p : ℂ × ℂ) : ℕ := by
  classical
  exact if h : ∃ n : ℕ, 0 < n ∧ n ≤ cap ∧ R < ‖orbit n p‖ then Nat.find h else 0

/-- Radius-normalized log-log correction at a chosen iteration. -/
noncomputable def smoothRadius (R : ℝ) (n : ℕ) (r : ℝ) : ℝ :=
  n - Real.log (Real.log r / Real.log R) / Real.log 2

/-- Ideal radius-normalized smooth count on the fixed iterate branch.
This matches the shader's indexing when `n=i+1` and `R=sqrt(ESC_RADIUS_2)`.
The shader's numerical clamps and subsequent black mask are separate. -/
noncomputable def smoothBranch (R : ℝ) (n : ℕ) (p : ℂ × ℂ) : ℝ :=
  smoothRadius R n ‖orbit n p‖

/-- Finite-cap count before the shader's positive-count mask. -/
noncomputable def finiteSmooth (R : ℝ) (cap : ℕ) (p : ℂ × ℂ) : ℝ :=
  if firstEscape R cap p = 0 then 0 else smoothBranch R (firstEscape R cap p) p

/-- Every finite orbit is smooth in both the parameter and initial sample. -/
theorem orbit_contDiff (n : ℕ) : ContDiff ℝ ⊤ (orbit n) := by
  induction n with
  | zero => exact contDiff_snd
  | succ n ih => exact (ih.pow 2).add contDiff_fst

/-- A verified first crossing identifies the finite-cap selector exactly. -/
theorem firstEscape_eq {R : ℝ} {cap n : ℕ} {p : ℂ × ℂ}
    (hn : 0 < n) (hcap : n ≤ cap)
    (hbefore : ∀ k : ℕ, 0 < k → k < n → ‖orbit k p‖ ≤ R)
    (hafter : R < ‖orbit n p‖) : firstEscape R cap p = n := by
  classical
  have hex : ∃ k : ℕ, 0 < k ∧ k ≤ cap ∧ R < ‖orbit k p‖ := ⟨n, hn, hcap, hafter⟩
  rw [firstEscape, dif_pos hex, Nat.find_eq_iff]
  exact ⟨⟨hn, hcap, hafter⟩,
    fun k hkn hk => (not_lt_of_ge (hbefore k hk.1 hkn)) hk.2.2⟩

/-- Exhausting a finite budget without a crossing yields the unresolved
sentinel. This statement makes no claim about the infinite orbit. -/
theorem firstEscape_of_unresolved {R : ℝ} {cap : ℕ} {p : ℂ × ℂ}
    (hbound : ∀ k : ℕ, 0 < k → k ≤ cap → ‖orbit k p‖ ≤ R) :
    firstEscape R cap p = 0 := by
  exact dif_neg (fun ⟨k, hk, hkcap, hescape⟩ => (not_lt_of_ge (hbound k hk hkcap)) hescape)

/-- Strict pre-bailout inequalities persist in one joint neighborhood. -/
theorem firstEscape_eventually_eq {R : ℝ} {cap n : ℕ} {p : ℂ × ℂ}
    (hn : 0 < n) (hcap : n ≤ cap)
    (hbefore : ∀ k : ℕ, 0 < k → k < n → ‖orbit k p‖ < R)
    (hafter : R < ‖orbit n p‖) :
    ∀ᶠ q in 𝓝 p, firstEscape R cap q = n := by
  have hpre : ∀ᶠ q in 𝓝 p, ∀ k ∈ Finset.Ioo 0 n, ‖orbit k q‖ < R :=
    (Filter.eventually_all_finset (Finset.Ioo 0 n)).mpr fun k hk =>
      ((orbit_contDiff k).continuous.norm.continuousAt).eventually_lt
        continuousAt_const (hbefore k (Finset.mem_Ioo.mp hk).1 (Finset.mem_Ioo.mp hk).2)
  filter_upwards [hpre, continuousAt_const.eventually_lt
    ((orbit_contDiff n).continuous.norm.continuousAt) hafter] with q hqpre hqafter
  exact firstEscape_eq hn hcap
    (fun k hk hkn => (hqpre k (Finset.mem_Ioo.mpr ⟨hk, hkn⟩)).le) hqafter

/-- Smoothness of the literal fixed finite-orbit log-log expression. -/
theorem smoothBranch_contDiffAt {R : ℝ} {n : ℕ} {p : ℂ × ℂ}
    (hR : 1 < R) (hz : 1 < ‖orbit n p‖) :
    ContDiffAt ℝ ⊤ (smoothBranch R n) p := by
  have hnorm := (orbit_contDiff n).contDiffAt.norm ℝ
    (norm_pos_iff.mp (lt_trans zero_lt_one hz))
  exact contDiffAt_const.sub
    ((((hnorm.log (ne_of_gt (lt_trans zero_lt_one hz))).div_const (Real.log R)).log
      (ne_of_gt (div_pos (Real.log_pos hz) (Real.log_pos hR)))).div_const (Real.log 2))

/-- The selected finite count is genuinely smooth wherever its stopping
index has strict margin. This is joint smoothness in `(c,z)`. -/
theorem finiteSmooth_contDiffAt {R : ℝ} {cap n : ℕ} {p : ℂ × ℂ}
    (hR : 1 < R) (hn : 0 < n) (hcap : n ≤ cap)
    (hbefore : ∀ k : ℕ, 0 < k → k < n → ‖orbit k p‖ < R)
    (hafter : R < ‖orbit n p‖) :
    ContDiffAt ℝ ⊤ (finiteSmooth R cap) p := by
  apply (smoothBranch_contDiffAt hR (hR.trans hafter)).congr_of_eventuallyEq
  filter_upwards [firstEscape_eventually_eq hn hcap hbefore hafter] with q hq
  simp only [finiteSmooth, hq, if_neg hn.ne']

/-- The palette's square-root field is smooth on a strict stopping branch
provided the selected smooth count is positive. -/
theorem sqrt_finiteSmooth_contDiffAt {R : ℝ} {cap n : ℕ} {p : ℂ × ℂ}
    (hR : 1 < R) (hn : 0 < n) (hcap : n ≤ cap)
    (hbefore : ∀ k : ℕ, 0 < k → k < n → ‖orbit k p‖ < R)
    (hafter : R < ‖orbit n p‖) (hpositive : 0 < finiteSmooth R cap p) :
    ContDiffAt ℝ ⊤ (fun q => Real.sqrt (finiteSmooth R cap q)) p := by
  exact (finiteSmooth_contDiffAt hR hn hcap hbefore hafter).sqrt hpositive.ne'

/-- At the threshold, the correction on that branch is exactly its index. -/
theorem smoothRadius_at_threshold {R : ℝ} (hR : 1 < R) (n : ℕ) :
    smoothRadius R n R = n := by
  simp [smoothRadius, (Real.log_pos hR).ne']

/-- Adjacent finite log-log formulas need not agree at bailout. For a positive
real quadratic parameter, the next value after the threshold `R` is `R²+c`;
its next-index correction is strictly smaller than the threshold-index one.
This obstruction holds for every finite `R>1`, even when numerically tiny. -/
theorem positive_parameter_threshold_mismatch {R c : ℝ} (hR : 1 < R)
    (hc : 0 < c) (n : ℕ) :
    smoothRadius R (n + 1) (R ^ 2 + c) < smoothRadius R n R := by
  have hlogR : 0 < Real.log R := Real.log_pos hR
  have hlog : 2 * Real.log R < Real.log (R ^ 2 + c) := by
    simpa only [Real.log_pow, Nat.cast_ofNat] using
      Real.log_lt_log (pow_pos (lt_trans zero_lt_one hR) 2) (lt_add_of_pos_right (R ^ 2) hc)
  have hratio : 2 < Real.log (R ^ 2 + c) / Real.log R := (lt_div_iff₀ hlogR).mpr hlog
  have hcorrection : 1 < Real.log (Real.log (R ^ 2 + c) / Real.log R) / Real.log 2 :=
    (one_lt_div (Real.log_pos (by norm_num : (1 : ℝ) < 2))).mpr
      (Real.log_lt_log (by norm_num : (0 : ℝ) < 2) hratio)
  rw [smoothRadius_at_threshold hR, smoothRadius, Nat.cast_add, Nat.cast_one]
  linarith

end FractalSync.PaletteEscape
