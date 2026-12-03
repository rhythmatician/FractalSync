import FractalSync.JuliaEffectSpectrum
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.BilinearForm

/-!
# Mechanical metric for the Julia scale/turn response (#271)

The response rows are covectors. Their kernel lines do not depend on a metric,
whereas their metric gradients and the cost of a prescribed response do. All
matrices here use the same Cartesian parameter coordinates as
`JuliaEffectSpectrum`; no product-type norm is interpreted as Euclidean.

For a symmetric positive-definite mechanical matrix `G`, this module raises
the covectors by `G⁻¹`, identifies the metric steepest headings, and pulls `G`
back to effect-rate coordinates. These are exact-real, pointwise statements.
-/

namespace FractalSync.JuliaEffectMetric

open FractalSync.JuliaEffectSpectrum

noncomputable section

/-- The mechanical pairing in Cartesian parameter coordinates. -/
def metricPairing (G : Matrix (Fin 2) (Fin 2) ℝ) (v w : Fin 2 → ℝ) : ℝ :=
  dotProduct v (G.mulVec w)

/-- Raise a response covector using the mechanical metric. -/
def raisedGradient (G : Matrix (Fin 2) (Fin 2) ℝ) (q : Fin 2 → ℝ) : Fin 2 → ℝ :=
  (G⁻¹).mulVec q

theorem metricPairing_symm {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.IsSymm)
    (v w : Fin 2 → ℝ) : metricPairing G v w = metricPairing G w v := by
  rw [metricPairing, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hG.eq,
    dotProduct_comm]
  rfl

/-- The two nonzero effect axes give an orthogonal coordinate decomposition. -/
theorem axis_decomposition {g : ℂ} (hg : g ≠ 0) (v : Fin 2 → ℝ) :
    v = (dotProduct (scaleAxis g) v / gainSq g) • scaleAxis g +
      (dotProduct (turnAxis g) v / gainSq g) • turnAxis g := by
  funext i
  fin_cases i
  all_goals simp [scaleAxis, turnAxis, dotProduct, Fin.sum_univ_two]
  all_goals field_simp [(gainSq_pos hg).ne']
  all_goals dsimp [gainSq]
  all_goals ring

/-- The constant-scale tangent line is the pure-turn line, independently of
which mechanical metric is used to measure its length. -/
theorem scale_kernel_iff {g : ℂ} (hg : g ≠ 0) (v : Fin 2 → ℝ) :
    dotProduct (scaleAxis g) v = 0 ↔ ∃ t : ℝ, v = t • turnAxis g := by
  refine ⟨fun h => ⟨dotProduct (turnAxis g) v / gainSq g, ?_⟩, ?_⟩
  · simpa only [h, zero_div, zero_smul, zero_add] using axis_decomposition hg v
  · rintro ⟨t, rfl⟩
    simp only [dotProduct_smul, axes_orthogonal, smul_zero]

/-- The constant-turn tangent line is the pure-scale line. -/
theorem turn_kernel_iff {g : ℂ} (hg : g ≠ 0) (v : Fin 2 → ℝ) :
    dotProduct (turnAxis g) v = 0 ↔ ∃ s : ℝ, v = s • scaleAxis g := by
  refine ⟨fun h => ⟨dotProduct (scaleAxis g) v / gainSq g, ?_⟩, ?_⟩
  · simpa only [h, zero_div, zero_smul, add_zero] using axis_decomposition hg v
  · rintro ⟨s, rfl⟩
    simp only [dotProduct_smul, dotProduct_comm (turnAxis g) (scaleAxis g),
      axes_orthogonal, smul_zero]

/-- A Euclidean orthogonal effect pair stays orthogonal in a symmetric metric
exactly when both effect axes are principal directions of its matrix.
For `g ≠ 0` the two axes are nonzero, so these are eigenvector equations. -/
theorem metric_axes_orthogonal_iff_principal {G : Matrix (Fin 2) (Fin 2) ℝ}
    (hG : G.IsSymm) {g : ℂ} (hg : g ≠ 0) :
    metricPairing G (scaleAxis g) (turnAxis g) = 0 ↔
      ∃ α β : ℝ, G.mulVec (scaleAxis g) = α • scaleAxis g ∧
        G.mulVec (turnAxis g) = β • turnAxis g := by
  constructor
  · intro h
    have hts : metricPairing G (turnAxis g) (scaleAxis g) = 0 :=
      (metricPairing_symm hG _ _).trans h
    refine ⟨metricPairing G (scaleAxis g) (scaleAxis g) / gainSq g,
      metricPairing G (turnAxis g) (turnAxis g) / gainSq g, ?_, ?_⟩
    · simpa only [metricPairing, show dotProduct (turnAxis g) (G.mulVec (scaleAxis g)) = 0
          from hts, zero_div, zero_smul, add_zero] using
        axis_decomposition hg (G.mulVec (scaleAxis g))
    · simpa only [metricPairing, show dotProduct (scaleAxis g) (G.mulVec (turnAxis g)) = 0
          from h, zero_div, zero_smul, zero_add] using
        axis_decomposition hg (G.mulVec (turnAxis g))
  · rintro ⟨α, β, _, hβ⟩
    simp only [metricPairing, hβ, dotProduct_smul, axes_orthogonal, smul_zero]

/-- Every conformal metric preserves the Cartesian right angle. Positivity
of `κ` is required to interpret this matrix as a positive-definite metric. -/
theorem conformal_axes_orthogonal (κ : ℝ) (g : ℂ) :
    metricPairing (κ • (1 : Matrix (Fin 2) (Fin 2) ℝ))
      (scaleAxis g) (turnAxis g) = 0 := by
  simp only [metricPairing, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul,
    axes_orthogonal, smul_zero]

theorem metricPairing_pos {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    {v : Fin 2 → ℝ} (hv : v ≠ 0) : 0 < metricPairing G v v :=
  hG.2 v hv

theorem metricPairing_nonneg {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    (v : Fin 2 → ℝ) : 0 ≤ metricPairing G v v :=
  hG.posSemidef.2 v

theorem metric_cauchy_schwarz_sq {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    (v w : Fin 2 → ℝ) :
    metricPairing G v w ^ 2 ≤ metricPairing G v v * metricPairing G w w := by
  simpa only [Matrix.toBilin'_apply'] using
    G.toBilin'.apply_sq_le_of_symm
      (fun x => (Matrix.toBilin'_apply' G x x).symm ▸ metricPairing_nonneg hG x)
      ⟨fun x y => by simpa only [Matrix.toBilin'_apply', RingHom.id_apply] using
        metricPairing_symm (G := G) hG.1 x y⟩ v w

/-- The raised covector is the metric gradient, characterized by its pairing
with every parameter velocity. -/
theorem metric_raisedGradient {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    (v q : Fin 2 → ℝ) : metricPairing G v (raisedGradient G q) = dotProduct v q := by
  simp only [metricPairing, raisedGradient, Matrix.mulVec_mulVec,
    Matrix.mul_nonsing_inv G (isUnit_iff_ne_zero.mpr hG.det_pos.ne'), Matrix.one_mulVec]

theorem raisedGradient_pairing {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    (q v : Fin 2 → ℝ) : metricPairing G (raisedGradient G q) v = dotProduct q v :=
  (metricPairing_symm (G := G) hG.1 _ _).trans
    ((metric_raisedGradient hG v q).trans (dotProduct_comm v q))

/-- The kernel of an effect covector is unchanged by a mechanical metric:
it is exactly the metric-orthogonal complement of the raised gradient. -/
theorem raisedGradient_kernel {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    (q v : Fin 2 → ℝ) :
    metricPairing G (raisedGradient G q) v = 0 ↔ dotProduct q v = 0 := by
  rw [raisedGradient_pairing hG]

theorem metric_scale_kernel_iff {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    {g : ℂ} (hg : g ≠ 0) (v : Fin 2 → ℝ) :
    metricPairing G (raisedGradient G (scaleAxis g)) v = 0 ↔
      ∃ t : ℝ, v = t • turnAxis g :=
  (raisedGradient_kernel hG _ _).trans (scale_kernel_iff hg v)

theorem metric_turn_kernel_iff {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    {g : ℂ} (hg : g ≠ 0) (v : Fin 2 → ℝ) :
    metricPairing G (raisedGradient G (turnAxis g)) v = 0 ↔
      ∃ s : ℝ, v = s • scaleAxis g :=
  (raisedGradient_kernel hG _ _).trans (turn_kernel_iff hg v)

/-- Squared dual-metric norm of a response covector. -/
def dualGainSq (G : Matrix (Fin 2) (Fin 2) ℝ) (q : Fin 2 → ℝ) : ℝ :=
  dotProduct q (raisedGradient G q)

theorem dualGainSq_pos {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    {q : Fin 2 → ℝ} (hq : q ≠ 0) : 0 < dualGainSq G q :=
  metricPairing_pos hG.inv hq

theorem raisedGradient_sq {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    (q : Fin 2 → ℝ) :
    metricPairing G (raisedGradient G q) (raisedGradient G q) = dualGainSq G q :=
  raisedGradient_pairing hG q (raisedGradient G q)

theorem covector_response_sq_le {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    (q v : Fin 2 → ℝ) :
    dotProduct q v ^ 2 ≤ dualGainSq G q * metricPairing G v v := by
  simpa only [raisedGradient_pairing hG, raisedGradient_sq hG] using
    metric_cauchy_schwarz_sq hG (raisedGradient G q) v

theorem metricPairing_smul_left (G : Matrix (Fin 2) (Fin 2) ℝ) (a : ℝ)
    (v w : Fin 2 → ℝ) : metricPairing G (a • v) w = a * metricPairing G v w :=
  smul_dotProduct a v (G.mulVec w)

theorem metricPairing_smul_right (G : Matrix (Fin 2) (Fin 2) ℝ) (a : ℝ)
    (v w : Fin 2 → ℝ) : metricPairing G v (a • w) = a * metricPairing G v w := by
  simp only [metricPairing, Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul]

/-- The positive steepest heading, normalized by intrinsic speed. -/
def steepestHeading (G : Matrix (Fin 2) (Fin 2) ℝ) (q : Fin 2 → ℝ) : Fin 2 → ℝ :=
  (Real.sqrt (dualGainSq G q))⁻¹ • raisedGradient G q

theorem steepestHeading_unit {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    {q : Fin 2 → ℝ} (hq : q ≠ 0) :
    metricPairing G (steepestHeading G q) (steepestHeading G q) = 1 := by
  rw [steepestHeading, metricPairing_smul_left, metricPairing_smul_right,
    raisedGradient_sq hG]
  field_simp [(Real.sqrt_pos.mpr (dualGainSq_pos hG hq)).ne']
  exact (Real.sq_sqrt (dualGainSq_pos hG hq).le).symm

theorem steepestHeading_response {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    {q : Fin 2 → ℝ} (hq : q ≠ 0) :
    dotProduct q (steepestHeading G q) = Real.sqrt (dualGainSq G q) := by
  simp only [steepestHeading, dotProduct_smul, smul_eq_mul]
  field_simp [(Real.sqrt_pos.mpr (dualGainSq_pos hG hq)).ne']
  exact (Real.sq_sqrt (dualGainSq_pos hG hq).le).symm

/-- The normalized raised gradient maximizes signed increase over the entire
intrinsic unit ball. This is distinct from requiring a pure scale/turn effect. -/
theorem steepestHeading_max {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    {q : Fin 2 → ℝ} (hq : q ≠ 0) (v : Fin 2 → ℝ)
    (hv : metricPairing G v v ≤ 1) :
    dotProduct q v ≤ dotProduct q (steepestHeading G q) := by
  rw [steepestHeading_response hG hq]
  exact Real.le_sqrt_of_sq_le ((covector_response_sq_le hG q v).trans
    ((mul_le_mul_of_nonneg_left hv (dualGainSq_pos hG hq).le).trans_eq (mul_one _)))

theorem responseMatrix_mul (g h : ℂ) :
    responseMatrix g * responseMatrix h = responseMatrix (g * h) := by
  ext i j
  fin_cases i <;> fin_cases j
  all_goals simp [responseMatrix, Matrix.mul_apply, Fin.sum_univ_two,
    Complex.mul_re, Complex.mul_im]
  all_goals ring

theorem responseMatrix_inv {g : ℂ} (hg : g ≠ 0) :
    (responseMatrix g)⁻¹ = responseMatrix g⁻¹ := by
  apply Matrix.inv_eq_right_inv
  rw [responseMatrix_mul, mul_inv_cancel₀ hg]
  simp [responseMatrix, Matrix.one_fin_two]

theorem responseMatrix_isUnit {g : ℂ} (hg : g ≠ 0) : IsUnit (responseMatrix g) := by
  simpa only [Matrix.isUnit_iff_isUnit_det, response_det, isUnit_iff_ne_zero] using
    (gainSq_pos hg).ne'

theorem response_inverse_mulVec {g : ℂ} (hg : g ≠ 0) (r : Fin 2 → ℝ) :
    (responseMatrix g).mulVec (((responseMatrix g)⁻¹).mulVec r) = r := by
  simp only [Matrix.mulVec_mulVec,
    Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp (responseMatrix_isUnit hg)),
    Matrix.one_mulVec]

theorem inverse_response_mulVec {g : ℂ} (hg : g ≠ 0) (v : Fin 2 → ℝ) :
    ((responseMatrix g)⁻¹).mulVec ((responseMatrix g).mulVec v) = v := by
  simp only [Matrix.mulVec_mulVec,
    Matrix.nonsing_inv_mul _ ((Matrix.isUnit_iff_isUnit_det _).mp (responseMatrix_isUnit hg)),
    Matrix.one_mulVec]

/-- Intrinsic squared cost, expressed in scale/turn rate coordinates. -/
def rateMetric (G : Matrix (Fin 2) (Fin 2) ℝ) (g : ℂ) :
    Matrix (Fin 2) (Fin 2) ℝ :=
  ((responseMatrix g)⁻¹).transpose * G * (responseMatrix g)⁻¹

theorem rateMetric_posDef {G : Matrix (Fin 2) (Fin 2) ℝ} (hG : G.PosDef)
    {g : ℂ} (hg : g ≠ 0) : (rateMetric G g).PosDef := by
  exact hG.conjTranspose_mul_mul_same (Matrix.mulVec_injective_iff_isUnit.mpr
    (Matrix.isUnit_nonsing_inv_iff.mpr (responseMatrix_isUnit hg)))

/-- This is the actual congruence cost identity, without a spectral or
conditioning approximation. -/
theorem rateMetric_cost (G : Matrix (Fin 2) (Fin 2) ℝ) (g : ℂ) (r : Fin 2 → ℝ) :
    metricPairing G (((responseMatrix g)⁻¹).mulVec r)
      (((responseMatrix g)⁻¹).mulVec r) = metricPairing (rateMetric G g) r r := by
  unfold metricPairing rateMetric
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec r,
    Matrix.vecMul_transpose]

/-- The metric changes the cost, not the unique velocity for prescribed rates. -/
theorem response_velocity_iff {g : ℂ} (hg : g ≠ 0) (v r : Fin 2 → ℝ) :
    (responseMatrix g).mulVec v = r ↔ v = ((responseMatrix g)⁻¹).mulVec r :=
  ⟨fun h => (inverse_response_mulVec hg v).symm.trans
      (congrArg (((responseMatrix g)⁻¹).mulVec) h),
    fun h => (congrArg ((responseMatrix g).mulVec) h).trans
      (response_inverse_mulVec hg r)⟩

theorem rateMetric_velocity_cost (G : Matrix (Fin 2) (Fin 2) ℝ)
    {g : ℂ} (hg : g ≠ 0) (v : Fin 2 → ℝ) :
    metricPairing G v v = metricPairing (rateMetric G g)
      ((responseMatrix g).mulVec v) ((responseMatrix g).mulVec v) := by
  simpa only [inverse_response_mulVec hg] using
    rateMetric_cost G g ((responseMatrix g).mulVec v)

/-- For a positive-definite `G`, the speed budget is exactly the positive
quadratic budget in rate coordinates. -/
theorem rate_budget_iff (G : Matrix (Fin 2) (Fin 2) ℝ) {g : ℂ} (hg : g ≠ 0)
    (v r : Fin 2 → ℝ) (V : ℝ) (hresponse : (responseMatrix g).mulVec v = r) :
    metricPairing G v v ≤ V ^ 2 ↔ metricPairing (rateMetric G g) r r ≤ V ^ 2 := by
  rw [rateMetric_velocity_cost G hg v, hresponse]

/-- A conformal mechanical metric gives a scalar rate metric. For `κ > 0`
its positive speed-budget boundary is a circle in log-scale/radian coordinates. -/
theorem rateMetric_conformal (κ : ℝ) {g : ℂ} (hg : g ≠ 0) :
    rateMetric (κ • (1 : Matrix (Fin 2) (Fin 2) ℝ)) g =
      (κ / gainSq g) • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  rw [rateMetric, responseMatrix_inv hg, Matrix.mul_smul, Matrix.mul_one,
    Matrix.smul_mul, response_gram]
  simp only [gainSq_eq_norm_sq, norm_inv, inv_pow, smul_smul, div_eq_mul_inv]

theorem conformal_rate_cost (κ : ℝ) {g : ℂ} (hg : g ≠ 0) (r : Fin 2 → ℝ) :
    metricPairing (rateMetric (κ • (1 : Matrix (Fin 2) (Fin 2) ℝ)) g) r r =
      (κ / gainSq g) * (r 0 ^ 2 + r 1 ^ 2) := by
  rw [rateMetric_conformal κ hg, metricPairing, Matrix.smul_mulVec,
    Matrix.one_mulVec, dotProduct_smul]
  simp only [smul_eq_mul, dotProduct, Fin.sum_univ_two, pow_two]

/-- Explicit circular rate budget for a positive conformal mechanical metric. -/
theorem conformal_rate_budget_iff {κ : ℝ} (hκ : 0 < κ) {g : ℂ} (hg : g ≠ 0)
    (r : Fin 2 → ℝ) (V : ℝ) :
    metricPairing (rateMetric (κ • (1 : Matrix (Fin 2) (Fin 2) ℝ)) g) r r ≤ V ^ 2 ↔
      r 0 ^ 2 + r 1 ^ 2 ≤ V ^ 2 * gainSq g / κ := by
  rw [conformal_rate_cost κ hg r, div_mul_eq_mul_div, div_le_iff₀ (gainSq_pos hg),
    ← le_div_iff₀' hκ]

end

end FractalSync.JuliaEffectMetric
