import FractalSync.ProviderCertificates
import Mathlib.Analysis.Complex.Basic

/-!
# Quantitative camera tracking of a moving Julia landmark

The feature map is supplied with actual derivative bounds. These statements
bound point-position error in the camera; they neither identify a visual
feature nor assert that its surrounding Julia geometry remains unchanged.
The scalar pixel scale is `min(width,height) * zoom / BASE_SPAN` when the
shader's minimum zoom clamp is inactive.
-/

noncomputable section

namespace FractalSync.JuliaTracking

open Set

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Pixel displacement of the landmark from the camera's focus point.
The intended pixel scale is nonnegative. -/
def screenError (pixelScale : ℝ) (point camera : F) : ℝ :=
  pixelScale * ‖point - camera‖

/-- Camera rotation preserves the pixel error norm. -/
theorem screen_error_eq_rotated_norm (pixelScale : ℝ) (point camera : F)
    (rotation : F →ₗᵢ[ℝ] F) (hscale : 0 ≤ pixelScale) :
    ‖pixelScale • rotation (point - camera)‖ = screenError pixelScale point camera := by
  simp only [screenError, norm_smul, Real.norm_eq_abs, abs_of_nonneg hscale,
    rotation.norm_map]

omit [NormedSpace ℝ F] in
/-- Synchronous exact recentering has zero positional error at every scale.
No hypothesis on the parameter's speed is needed for this identity. -/
theorem exact_recentering (pixelScale : ℝ) (point : F) :
    screenError pixelScale point point = 0 := by
  simp [screenError]

omit [NormedSpace ℝ F] in
/-- A stale center incurs its localization error plus the landmark's motion.
The pixel scale may be chosen at the current frame, including a changing zoom. -/
theorem stale_screen_error (pixelScale error travel : ℝ) (previous current camera : F)
    (hscale : 0 ≤ pixelScale) (hcenter : ‖previous - camera‖ ≤ error)
    (hmotion : ‖current - previous‖ ≤ travel) :
    screenError pixelScale current camera ≤ pixelScale * (error + travel) := by
  simpa only [screenError, add_comm error] using
    mul_le_mul_of_nonneg_left
      ((norm_sub_le_norm_sub_add_norm_sub current previous camera).trans
        (add_le_add hmotion hcenter)) hscale

omit [NormedSpace ℝ E] [NormedSpace ℝ F] in
/-- A continuation certificate for the two parameter values composes directly
with a parameter-displacement budget and a camera localization bound. -/
theorem stale_screen_error_of_parameter_displacement
    (point : E → F) (oldParameter newParameter : E) (camera : F)
    (pixelScale error K step : ℝ) (hscale : 0 ≤ pixelScale) (hK : 0 ≤ K)
    (hcenter : ‖point oldParameter - camera‖ ≤ error)
    (hpoint : ‖point newParameter - point oldParameter‖ ≤
      K * ‖newParameter - oldParameter‖)
    (hparameter : ‖newParameter - oldParameter‖ ≤ step) :
    screenError pixelScale (point newParameter) camera ≤ pixelScale * (error + K * step) := by
  exact stale_screen_error pixelScale error (K * step)
    (point oldParameter) (point newParameter) camera hscale hcenter
    (hpoint.trans (mul_le_mul_of_nonneg_left hparameter hK))

/-- Complex branch derivatives give a finite parameter-step certificate when
the whole straight segment lies in a convex certified branch chart. -/
theorem complex_point_displacement (point derivative : ℂ → ℂ) (region : Set ℂ)
    (K : ℝ) (oldParameter newParameter : ℂ) (hconvex : Convex ℝ region)
    (hderivative : ∀ c ∈ region, HasDerivAt point (derivative c) c)
    (hbound : ∀ c ∈ region, ‖derivative c‖ ≤ K)
    (hold : oldParameter ∈ region) (hnew : newParameter ∈ region) :
    ‖point newParameter - point oldParameter‖ ≤ K * ‖newParameter - oldParameter‖ := by
  exact Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun c hc => (hderivative c hc).hasDerivWithinAt) hbound hconvex hold hnew

/-- A camera predictor using the measured parameter displacement and a stored
Jacobian. This does not predict an unknown future parameter trajectory. -/
def predictedCenter (center : F) (jacobian : E →L[ℝ] F) (delta : E) : F :=
  center + jacobian delta

/-- The exact Jacobian predictor has a quadratic error, provided the actual
Jacobian varies by at most `L` along the queried parameter segment. -/
theorem exact_predictor_error (point : E → F) (jacobian : E → E →L[ℝ] F)
    (c delta : E) (L : ℝ)
    (hd : ∀ t ∈ Icc (0 : ℝ) 1,
      HasFDerivAt point (jacobian (c + t • delta)) (c + t • delta))
    (hvariation : ∀ t ∈ Icc (0 : ℝ) 1,
      ‖jacobian (c + t • delta) - jacobian c‖ ≤ L * ‖t • delta‖) :
    ‖point (c + delta) - predictedCenter (point c) (jacobian c) delta‖ ≤
      L / 2 * ‖delta‖ ^ 2 := by
  simpa only [predictedCenter, sub_add_eq_sub_sub] using
    ProviderCertificates.first_order_remainder_bound point jacobian c delta L hd hvariation

/-- Position and Jacobian uncertainty enter separately from the nonlinear
Taylor error. Every bound concerns the actual feature map on this segment. -/
theorem predictor_error_with_uncertainty
    (point : E → F) (jacobian : E → E →L[ℝ] F) (c delta : E)
    (center : F) (approxJacobian : E →L[ℝ] F) (L positionError jacobianError : ℝ)
    (hd : ∀ t ∈ Icc (0 : ℝ) 1,
      HasFDerivAt point (jacobian (c + t • delta)) (c + t • delta))
    (hvariation : ∀ t ∈ Icc (0 : ℝ) 1,
      ‖jacobian (c + t • delta) - jacobian c‖ ≤ L * ‖t • delta‖)
    (hposition : ‖point c - center‖ ≤ positionError)
    (hjacobian : ‖jacobian c - approxJacobian‖ ≤ jacobianError) :
    ‖point (c + delta) - predictedCenter center approxJacobian delta‖ ≤
      positionError + jacobianError * ‖delta‖ + L / 2 * ‖delta‖ ^ 2 := by
  have hTaylor := exact_predictor_error point jacobian c delta L hd hvariation
  have hdelta : predictedCenter (point c) (jacobian c) delta -
      predictedCenter center approxJacobian delta =
      (point c - center) + (jacobian c - approxJacobian) delta := by
    simp only [predictedCenter, ContinuousLinearMap.sub_apply]
    abel
  have hD : ‖(jacobian c - approxJacobian) delta‖ ≤ jacobianError * ‖delta‖ :=
    ((jacobian c - approxJacobian).le_opNorm delta).trans
      (mul_le_mul_of_nonneg_right hjacobian (norm_nonneg delta))
  have hpred : ‖predictedCenter (point c) (jacobian c) delta -
      predictedCenter center approxJacobian delta‖ ≤
      positionError + jacobianError * ‖delta‖ := by
    simpa only [hdelta] using (norm_add_le (point c - center)
      ((jacobian c - approxJacobian) delta)).trans (add_le_add hposition hD)
  simpa only [add_comm (L / 2 * ‖delta‖ ^ 2)] using
    (norm_sub_le_norm_sub_add_norm_sub (point (c + delta))
      (predictedCenter (point c) (jacobian c) delta)
      (predictedCenter center approxJacobian delta)).trans (add_le_add hTaylor hpred)

/-- A pixel budget for an uncertain Jacobian predictor at the current zoom. -/
theorem predictor_screen_error
    (point : E → F) (jacobian : E → E →L[ℝ] F) (c delta : E)
    (center : F) (approxJacobian : E →L[ℝ] F)
    (pixelScale L positionError jacobianError : ℝ) (hscale : 0 ≤ pixelScale)
    (hd : ∀ t ∈ Icc (0 : ℝ) 1,
      HasFDerivAt point (jacobian (c + t • delta)) (c + t • delta))
    (hvariation : ∀ t ∈ Icc (0 : ℝ) 1,
      ‖jacobian (c + t • delta) - jacobian c‖ ≤ L * ‖t • delta‖)
    (hposition : ‖point c - center‖ ≤ positionError)
    (hjacobian : ‖jacobian c - approxJacobian‖ ≤ jacobianError) :
    screenError pixelScale (point (c + delta)) (predictedCenter center approxJacobian delta) ≤
      pixelScale * (positionError + jacobianError * ‖delta‖ + L / 2 * ‖delta‖ ^ 2) := by
  exact mul_le_mul_of_nonneg_left
    (predictor_error_with_uncertainty point jacobian c delta center approxJacobian
      L positionError jacobianError hd hvariation hposition hjacobian) hscale

/-- Integrating the actual composed derivative bounds landmark motion on a
time interval. Only the actual parameter path must remain in the branch chart;
no convexity of a larger parameter region is required. -/
theorem point_motion_bound (point : E → F) (jacobian : E → E →L[ℝ] F)
    (parameter velocity : ℝ → E) (t h K V : ℝ) (hh : 0 ≤ h) (hK : 0 ≤ K)
    (hparameter : ∀ s ∈ Icc t (t + h), HasDerivAt parameter (velocity s) s)
    (hpoint : ∀ s ∈ Icc t (t + h),
      HasFDerivAt point (jacobian (parameter s)) (parameter s))
    (hjacobian : ∀ s ∈ Icc t (t + h), ‖jacobian (parameter s)‖ ≤ K)
    (hvelocity : ∀ s ∈ Icc t (t + h), ‖velocity s‖ ≤ V) :
    ‖point (parameter (t + h)) - point (parameter t)‖ ≤ K * V * h := by
  have hd : ∀ s ∈ Icc t (t + h),
      HasDerivAt (fun u => point (parameter u))
        (jacobian (parameter s) (velocity s)) s :=
    fun s hs => (hpoint s hs).comp_hasDerivAt s (hparameter s hs)
  have hv : ∀ s ∈ Icc t (t + h),
      ‖jacobian (parameter s) (velocity s)‖ ≤ K * V :=
    fun s hs => ((jacobian (parameter s)).le_opNorm (velocity s)).trans
      (mul_le_mul (hjacobian s hs) (hvelocity s hs) (norm_nonneg _) hK)
  simpa only [add_sub_cancel_left] using
    norm_image_sub_le_of_norm_deriv_le_segment'
      (fun s hs => (hd s hs).hasDerivWithinAt)
      (fun s hs => hv s (Ico_subset_Icc_self hs))
      (t + h) (show t + h ∈ Icc t (t + h) from ⟨le_add_of_nonneg_right hh, le_rfl⟩)

/-- End-to-end stale-camera bound from actual feature and parameter derivatives.
The age `h` includes any interval during which the parameter moves while the
camera remains at its old center. Synchronous exact recentering is separate. -/
theorem stale_screen_error_of_derivatives
    (point : E → F) (jacobian : E → E →L[ℝ] F)
    (parameter velocity : ℝ → E) (camera : F) (t h K V pixelScale error : ℝ)
    (hh : 0 ≤ h) (hK : 0 ≤ K) (hscale : 0 ≤ pixelScale)
    (hparameter : ∀ s ∈ Icc t (t + h), HasDerivAt parameter (velocity s) s)
    (hpoint : ∀ s ∈ Icc t (t + h),
      HasFDerivAt point (jacobian (parameter s)) (parameter s))
    (hjacobian : ∀ s ∈ Icc t (t + h), ‖jacobian (parameter s)‖ ≤ K)
    (hvelocity : ∀ s ∈ Icc t (t + h), ‖velocity s‖ ≤ V)
    (hcenter : ‖point (parameter t) - camera‖ ≤ error) :
    screenError pixelScale (point (parameter (t + h))) camera ≤
      pixelScale * (error + K * V * h) := by
  exact stale_screen_error pixelScale error (K * V * h)
    (point (parameter t)) (point (parameter (t + h))) camera hscale hcenter
    (point_motion_bound point jacobian parameter velocity t h K V hh hK
      hparameter hpoint hjacobian hvelocity)

/-- Solving the sufficient stale-camera error envelope for parameter speed.
This is equivalence of budgets, not a necessity claim for every trajectory. -/
theorem stale_budget_iff_rate (pixelScale error K V h tolerance : ℝ)
    (hscale : 0 < pixelScale) (hK : 0 < K) (hh : 0 < h) :
    pixelScale * (error + K * V * h) ≤ tolerance ↔
      V ≤ (tolerance / pixelScale - error) / (K * h) := by
  rw [← le_div_iff₀' hscale, le_div_iff₀ (mul_pos hK hh)]
  constructor <;> intro hbound <;> nlinarith

/-- A nonzero certified world-coordinate error gives the corresponding
maximum zoom for the pixel-error budget. A zero error needs no finite cap. -/
theorem zoom_budget_iff (resolution zoom baseSpan error tolerance : ℝ)
    (hresolution : 0 < resolution) (hspan : 0 < baseSpan) (herror : 0 < error) :
    (resolution * zoom / baseSpan) * error ≤ tolerance ↔
      zoom ≤ tolerance * baseSpan / (resolution * error) := by
  rw [div_mul_eq_mul_div, div_le_iff₀ hspan, le_div_iff₀ (mul_pos hresolution herror)]
  ring_nf

/-- With exact initial position and Jacobian, the quadratic predictor budget
allows parameter steps proportional to the inverse square root of pixel scale. -/
theorem quadratic_budget_iff_step (pixelScale L step tolerance : ℝ)
    (hscale : 0 < pixelScale) (hL : 0 < L) (hstep : 0 ≤ step)
    (htolerance : 0 ≤ tolerance) :
    pixelScale * (L / 2 * step ^ 2) ≤ tolerance ↔
      step ≤ Real.sqrt (2 * tolerance / (pixelScale * L)) := by
  rw [Real.le_sqrt hstep (div_nonneg (mul_nonneg (by norm_num) htolerance)
    (mul_pos hscale hL).le), le_div_iff₀ (mul_pos hscale hL)]
  constructor <;> intro hbound <;> nlinarith

end FractalSync.JuliaTracking
