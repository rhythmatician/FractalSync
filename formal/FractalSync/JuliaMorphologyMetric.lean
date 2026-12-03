import FractalSync.JuliaMarkedBranch
import FractalSync.ScaleMetric
import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Data.Real.Sqrt
import Mathlib.Topology.Order.Compact

/-!
# Metrics induced by quadratic motion

The supremum below measures a supplied infinitesimal conjugacy on a whole
invariant set. Its positivity follows from the inhomogeneous quadratic
conjugacy equation. Existence and regularity of that conjugacy are separate
analytic premises, not axioms introduced by this module.

The marked-effect identities use the actual derivatives already proved in
`JuliaMarkedBranch`. The graph-metric comparison uses `ScaleMetric.metric`.
Neither observable is identified with the current escape-time renderer.
-/

namespace FractalSync.JuliaMorphologyMetric

open FractalSync.JuliaMarkedBranch FractalSync.JuliaEffectSpectrum
open scoped InnerProductSpace NNReal

noncomputable section

/-- Largest infinitesimal point speed per unit complex parameter displacement.
The bounds below explicitly require a nonempty set and a bounded image. -/
def motionGain (J : Set ℂ) (V : ℂ → ℂ) : ℝ :=
  sSup ((fun z => ‖V z‖) '' J)

/-- Compactness and continuity supply the boundedness required by the supremum. -/
theorem motionImage_bddAbove {J : Set ℂ} {V : ℂ → ℂ}
    (hJ : IsCompact J) (hV : ContinuousOn V J) :
    BddAbove ((fun z => ‖V z‖) '' J) := by
  exact (hJ.image_of_continuousOn hV.norm).bddAbove

/-- A jointly continuous labelled response field has a continuous gain on compact labels.
The statement does not assert differentiability of a supremum. -/
theorem continuous_motionGain {K : Set ℂ} {W : ℂ → ℂ → ℂ}
    (hK : IsCompact K) (hW : Continuous (fun p : ℂ × ℂ => W p.1 p.2)) :
    Continuous (fun c => motionGain K (W c)) := by
  exact hK.continuous_sSup hW.norm

/-- Transporting labels onto a set preserves the whole-set supremum. -/
theorem motionGain_image (K : Set ℂ) (H V : ℂ → ℂ) :
    motionGain (H '' K) V = motionGain K (V ∘ H) := by
  simp only [motionGain, Set.image_image, Function.comp_def]

theorem norm_le_motionGain {J : Set ℂ} {V : ℂ → ℂ}
    (hb : BddAbove ((fun z => ‖V z‖) '' J)) {z : ℂ} (hz : z ∈ J) :
    ‖V z‖ ≤ motionGain J V := by
  exact le_csSup hb ⟨z, hz, rfl⟩

/-- The parameter term in `z² + c` prevents a vanishing motion metric on a
nonempty forward-invariant set satisfying the infinitesimal conjugacy equation. -/
theorem motionGain_pos {c : ℂ} {J : Set ℂ} {V : ℂ → ℂ}
    (hne : J.Nonempty) (hb : BddAbove ((fun z => ‖V z‖) '' J))
    (hinv : ∀ z ∈ J, z ^ 2 + c ∈ J)
    (heq : ∀ z ∈ J, V (z ^ 2 + c) = 1 + 2 * z * V z) :
    0 < motionGain J V := by
  obtain ⟨z, hz⟩ := hne
  by_contra! hzero
  have hv : V z = 0 := norm_le_zero_iff.mp ((norm_le_motionGain hb hz).trans hzero)
  have hfv : V (z ^ 2 + c) = 0 :=
    norm_le_zero_iff.mp ((norm_le_motionGain hb (hinv z hz)).trans hzero)
  simpa [hv, hfv] using heq z hz

/-- Complex-linear point motion is bounded in every real tangent direction. -/
theorem point_speed_le_motionGain {J : Set ℂ} {V : ℂ → ℂ}
    (hb : BddAbove ((fun z => ‖V z‖) '' J)) {z : ℂ} (hz : z ∈ J) (v : ℂ) :
    ‖V z * v‖ ≤ motionGain J V * ‖v‖ := by
  exact (norm_mul _ _).trans_le
    (mul_le_mul_of_nonneg_right (norm_le_motionGain hb hz) (norm_nonneg v))

/-- A whole-set bound determines an upper bound on the induced gain. -/
theorem motionGain_le_of_point_bounds {J : Set ℂ} {V : ℂ → ℂ} {B : ℝ}
    (hne : J.Nonempty) (hB : ∀ z ∈ J, ‖V z‖ ≤ B) :
    motionGain J V ≤ B := by
  exact csSup_le (hne.image _) (fun _ ⟨z, hz, he⟩ => he ▸ hB z hz)

/-- Finite samples certify the continuum only together with a covering radius
and a spatial Lipschitz bound for the supplied motion field. -/
theorem motionGain_le_of_finite_cover {J : Set ℂ} {V : ℂ → ℂ}
    {L : ℝ≥0} {δ B : ℝ} (samples : Finset ℂ) (hne : J.Nonempty)
    (hLip : LipschitzOnWith L V J)
    (hcover : ∀ z ∈ J, ∃ p ∈ samples, p ∈ J ∧ dist z p ≤ δ)
    (hB : ∀ p ∈ samples, ‖V p‖ ≤ B) :
    motionGain J V ≤ B + L * δ := by
  apply motionGain_le_of_point_bounds hne
  intro z hz
  obtain ⟨p, hp, hpJ, hdist⟩ := hcover z hz
  have hd : dist (V z) (V p) ≤ L * δ :=
    (hLip.dist_le_mul z hz p hpJ).trans (mul_le_mul_of_nonneg_left hdist L.coe_nonneg)
  linarith [norm_sub_norm_le (V z) (V p), hB p hp,
    show ‖V z - V p‖ ≤ L * δ from hd]

/-- A positive majorant `b` supplies the reciprocal ruler `1/b`. The existing
rank-one graph correction can only increase the resulting speed bound. -/
theorem response_le_graphSpeed {b : ℝ} (hb : 0 < b) {w : ℂ}
    (hw : ‖w‖ ≤ b) (a : ℝ) (u v : ℂ) :
    ‖w * v‖ ≤ Real.sqrt (ScaleMetric.metric b⁻¹ a u v v) := by
  apply Real.le_sqrt_of_sq_le
  have hsq : ‖w‖ ^ 2 ≤ b ^ 2 := (sq_le_sq₀ (norm_nonneg w) hb.le).mpr hw
  have hg : b ^ 2 * ‖v‖ ^ 2 ≤ ScaleMetric.metric b⁻¹ a u v v := by
    simpa only [inv_pow, div_inv_eq_mul, mul_comm] using
      ScaleMetric.metric_norm_lower b⁻¹ a u v
  simpa only [norm_mul, mul_pow] using
    (mul_le_mul_of_nonneg_right hsq (sq_nonneg ‖v‖)).trans hg

/-- A certified whole-set majorant connects the induced motion bound to the
project's existing graph metric without an ideal-distance assumption. -/
theorem point_speed_le_graphSpeed {J : Set ℂ} {V : ℂ → ℂ}
    (hbdd : BddAbove ((fun z => ‖V z‖) '' J)) {z : ℂ} (hz : z ∈ J)
    {b : ℝ} (hb : 0 < b) (hmajorant : motionGain J V ≤ b)
    (a : ℝ) (u v : ℂ) :
    ‖V z * v‖ ≤ Real.sqrt (ScaleMetric.metric b⁻¹ a u v v) := by
  exact response_le_graphSpeed hb ((norm_le_motionGain hbdd hz).trans hmajorant) a u v

/-- The actual log-scale and centered-turn derivatives induce a conformal
quadratic form. Natural-log and radian units have equal weight here. -/
theorem marked_effect_energy {c : ℂ} (hc : branchDomain c)
    (hn : markedMultiplier c ≠ 0) (v : ℂ) :
    (fderiv ℝ inverseScale c v) ^ 2 + (fderiv ℝ (localTurn c) c v) ^ 2 =
      ‖inverseLogResponse (markedMultiplier c)‖ ^ 2 * ‖v‖ ^ 2 := by
  rw [(hasFDerivAt_inverseScale hc hn).fderiv, (hasFDerivAt_localTurn hc hn).fderiv]
  change gainSq (inverseLogResponse (markedMultiplier c) * v) = _
  rw [gainSq_eq_norm_sq, norm_mul, mul_pow]

/-- Closed form of the exact marked-effect conformal coefficient. -/
theorem marked_effect_energy_formula {c : ℂ} (hc : branchDomain c)
    (hn : markedMultiplier c ≠ 0) (v : ℂ) :
    (fderiv ℝ inverseScale c v) ^ 2 + (fderiv ℝ (localTurn c) c v) ^ 2 =
      4 / (‖markedMultiplier c‖ ^ 2 * ‖1 - markedMultiplier c‖ ^ 2) * ‖v‖ ^ 2 := by
  norm_num [marked_effect_energy hc hn, inverseLogResponse, norm_div, norm_mul,
    div_pow, mul_pow]

/-- Every nonzero parameter tangent has positive marked-effect energy on the
regular nonzero branch. Repelling behavior is needed only for its dynamical
inverse-return interpretation, not for this differential identity. -/
theorem marked_effect_energy_pos {c : ℂ} (hc : branchDomain c)
    (hn : markedMultiplier c ≠ 0) {v : ℂ} (hv : v ≠ 0) :
    0 < (fderiv ℝ inverseScale c v) ^ 2 + (fderiv ℝ (localTurn c) c v) ^ 2 := by
  rw [marked_effect_energy hc hn]
  exact mul_pos
    (pow_pos (norm_pos_iff.mpr (inverseLogResponse_ne_zero hn (branchDomain_simple hc))) 2)
    (pow_pos (norm_pos_iff.mpr hv) 2)

/-- A finite family of complex-differentiable landmarks induces a conformal
quadratic-form identity with scalar Euclidean weights. Positive metric
interpretation additionally requires the nondegeneracy hypotheses below. -/
theorem finite_landmark_energy {ι : Type*} [Fintype ι]
    (p : ι → ℂ → ℂ) (d : ι → ℂ) (weight : ι → ℝ) {c : ℂ}
    (hp : ∀ j, HasDerivAt (p j) (d j) c) (v : ℂ) :
    (∑ j, weight j * ‖fderiv ℝ (p j) c v‖ ^ 2) =
      (∑ j, weight j * ‖d j‖ ^ 2) * ‖v‖ ^ 2 := by
  have hd (j : ι) : fderiv ℝ (p j) c v = d j * v := by
    rw [(hp j).complexToReal_fderiv.fderiv]
    rfl
  simp only [hd, norm_mul, mul_pow, ← mul_assoc, Finset.sum_mul]

/-- The finite landmark metric is nondegenerate when some positive-weight
landmark has a nonzero complex derivative and all weights are nonnegative. -/
theorem finite_landmark_gain_pos {ι : Type*} [Fintype ι]
    (d : ι → ℂ) (weight : ι → ℝ) (hw : ∀ j, 0 ≤ weight j)
    (hactive : ∃ j, 0 < weight j ∧ d j ≠ 0) :
    0 < ∑ j, weight j * ‖d j‖ ^ 2 := by
  obtain ⟨j, hj, hd⟩ := hactive
  exact Finset.sum_pos' (fun i _ => mul_nonneg (hw i) (sq_nonneg ‖d i‖))
    ⟨j, Finset.mem_univ j, mul_pos hj (pow_pos (norm_pos_iff.mpr hd) 2)⟩

end

end FractalSync.JuliaMorphologyMetric
