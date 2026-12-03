import FractalSync.RecursiveRendering
import Mathlib.Tactic.Module

/-!
# Conserved-mass aggregation of additive filtered observations

Research for issue #283. The actual observable is a finite weighted sum.
Nonnegative weights and spatial regularity permit replacing a bounded subtree
by a representative while preserving its mass. A kernel-times-attribute model
also preserves the full weighted attribute sum.

These theorems apply to the defined additive filtered-field model. They are not
statements about opaque depth selection, shadows, arbitrary rasterization, or
an unverified implementation. In particular the occlusion counterexample in
`OcclusionStability` is not contradicted by a Lipschitz additive-field bound.
-/

namespace FractalSync.FilteredLOD

open scoped BigOperators NNReal

variable {Index Point Value : Type*}
  [NormedAddCommGroup Value] [NormedSpace ℝ Value]

def mass (samples : Finset Index) (weight : Index → ℝ) : ℝ := ∑ i ∈ samples, weight i

def weightedSum (samples : Finset Index) (weight : Index → ℝ) (value : Index → Value) : Value :=
  ∑ i ∈ samples, weight i • value i

/-- The two sums use the same labels and weights; subtraction respects that
correspondence exactly. -/
theorem weightedSum_sub (samples : Finset Index) (weight : Index → ℝ)
    (value reference : Index → Value) :
    weightedSum samples weight value - weightedSum samples weight reference =
      weightedSum samples weight (fun i => value i - reference i) := by
  simp only [weightedSum, smul_sub, Finset.sum_sub_distrib]

/-- The exact mass is the coefficient required by a constant representative. -/
theorem weightedSum_const (samples : Finset Index) (weight : Index → ℝ) (value : Value) :
    weightedSum samples weight (fun _ => value) = mass samples weight • value := by
  simp only [weightedSum, mass, Finset.sum_smul]

/-- Actual finite observation errors add with their nonnegative conserved
weights. This is a sum bound, not a bound on the number of summands. -/
theorem weightedSum_error (samples : Finset Index) (weight : Index → ℝ)
    (value reference : Index → Value) (error : Index → ℝ)
    (hw : ∀ i ∈ samples, 0 ≤ weight i)
    (he : ∀ i ∈ samples, ‖value i - reference i‖ ≤ error i) :
    ‖weightedSum samples weight value - weightedSum samples weight reference‖ ≤
      ∑ i ∈ samples, weight i * error i := by
  rw [weightedSum_sub]
  refine (norm_sum_le samples (fun i => weight i • (value i - reference i))).trans
    (Finset.sum_le_sum ?_)
  intro i hi
  simpa only [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw i hi)] using
    mul_le_mul_of_nonneg_left (he i hi) (hw i hi)

/-- A subtree enclosed within radius `radius` of `center` can be replaced by
its conserved mass at that center with error at most `mass * gain * radius`. -/
theorem aggregate_lipschitz_error [PseudoMetricSpace Point]
    (samples : Finset Index) (weight : Index → ℝ) (point : Index → Point)
    (observe : Point → Value) (gain : ℝ≥0) (center : Point) (radius : ℝ)
    (hw : ∀ i ∈ samples, 0 ≤ weight i) (hL : LipschitzWith gain observe)
    (hr : ∀ i ∈ samples, dist (point i) center ≤ radius) :
    ‖weightedSum samples weight (fun i => observe (point i)) -
      mass samples weight • observe center‖ ≤ mass samples weight * gain * radius := by
  have hb := weightedSum_error samples weight (fun i => observe (point i))
    (fun _ => observe center) (fun _ => (gain : ℝ) * radius) hw
    (fun i hi => by simpa only [dist_eq_norm] using hL.dist_le_mul_of_le (hr i hi))
  simpa only [weightedSum_const, ← Finset.sum_mul, mass, mul_assoc] using hb

/-- For normalized nonnegative weights, the total number of represented
samples does not appear in the filtered observation error. -/
theorem normalized_observation_error [PseudoMetricSpace Point]
    (samples : Finset Index) (weight : Index → ℝ) (point : Index → Point)
    (observe : Point → Value) (gain : ℝ≥0) (center : Point) (radius : ℝ)
    (hw : ∀ i ∈ samples, 0 ≤ weight i) (hmass : mass samples weight = 1)
    (hL : LipschitzWith gain observe)
    (hr : ∀ i ∈ samples, dist (point i) center ≤ radius) :
    ‖weightedSum samples weight (fun i => observe (point i)) - observe center‖ ≤
      (gain : ℝ) * radius := by
  simpa only [hmass, one_smul, one_mul] using
    aggregate_lipschitz_error samples weight point observe gain center radius hw hL hr

/-- A common scalar kernel value factors out without discarding the weighted
attribute sum. -/
theorem weightedSum_scalar (samples : Finset Index) (weight : Index → ℝ)
    (value : Index → Value) (scale : ℝ) :
    weightedSum samples weight (fun i => scale • value i) =
      scale • weightedSum samples weight value := by
  simp only [weightedSum, Finset.smul_sum, smul_smul, mul_comm]

/-- For a spatial scalar kernel and vector material attributes, store the
weighted attribute sum exactly. Spatial aggregation then costs at most the
kernel variation times the weighted attribute magnitudes. -/
theorem filtered_attribute_error [PseudoMetricSpace Point]
    (samples : Finset Index) (weight : Index → ℝ) (point : Index → Point)
    (material : Index → Value) (kernel : Point → ℝ) (gain : ℝ≥0)
    (center : Point) (radius : ℝ) (hw : ∀ i ∈ samples, 0 ≤ weight i)
    (hL : LipschitzWith gain kernel) (hr : ∀ i ∈ samples, dist (point i) center ≤ radius) :
    ‖weightedSum samples weight (fun i => kernel (point i) • material i) -
      kernel center • weightedSum samples weight material‖ ≤
        ((gain : ℝ) * radius) * ∑ i ∈ samples, weight i * ‖material i‖ := by
  have hlocal : ∀ i ∈ samples,
      ‖kernel (point i) • material i - kernel center • material i‖ ≤
        ((gain : ℝ) * radius) * ‖material i‖ := by
    intro i hi
    simpa only [← sub_smul, norm_smul, Real.norm_eq_abs, Real.dist_eq] using
      mul_le_mul_of_nonneg_right (hL.dist_le_mul_of_le (hr i hi)) (norm_nonneg (material i))
  have hb := weightedSum_error samples weight (fun i => kernel (point i) • material i)
    (fun i => kernel center • material i) (fun i => (gain : ℝ) * radius * ‖material i‖)
    hw hlocal
  simpa only [weightedSum_scalar, Finset.mul_sum, mul_assoc, mul_comm, mul_left_comm] using hb

/-- An approximate stored material summary adds a separate, explicitly scaled
error. Spatial filtering and attribute approximation are not conflated. -/
theorem filtered_attribute_summary_error [PseudoMetricSpace Point]
    (samples : Finset Index) (weight : Index → ℝ) (point : Index → Point)
    (material : Index → Value) (kernel : Point → ℝ) (gain : ℝ≥0)
    (center : Point) (radius summaryError : ℝ) (summary : Value)
    (hw : ∀ i ∈ samples, 0 ≤ weight i) (hL : LipschitzWith gain kernel)
    (hr : ∀ i ∈ samples, dist (point i) center ≤ radius)
    (hsummary : ‖weightedSum samples weight material - summary‖ ≤ summaryError) :
    ‖weightedSum samples weight (fun i => kernel (point i) • material i) -
      kernel center • summary‖ ≤
        ((gain : ℝ) * radius) * (∑ i ∈ samples, weight i * ‖material i‖) +
          |kernel center| * summaryError := by
  have hspatial := filtered_attribute_error samples weight point material kernel gain
    center radius hw hL hr
  have hmaterial : ‖kernel center • weightedSum samples weight material -
      kernel center • summary‖ ≤ |kernel center| * summaryError := by
    simpa only [← smul_sub, norm_smul, Real.norm_eq_abs] using
      mul_le_mul_of_nonneg_left hsummary (abs_nonneg (kernel center))
  exact (norm_sub_le_norm_sub_add_norm_sub
    (weightedSum samples weight (fun i => kernel (point i) • material i))
    (kernel center • weightedSum samples weight material) (kernel center • summary)).trans
      (add_le_add hspatial hmaterial)

end FractalSync.FilteredLOD
