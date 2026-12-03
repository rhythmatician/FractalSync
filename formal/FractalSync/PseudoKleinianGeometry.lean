import Mathlib.Geometry.Euclidean.Inversion.Calculus

/-!
# The actual orthogonal-affine inversion branch

These definitions represent a single regular pseudo-Kleinian outer branch.
The radius parameter is `R`, so the shader inversion size is `R ^ 2`.
The branch formula extends outside its admissible region; matching the complete
piecewise map requires separate fold, inversion, floor and bailout conditions.
-/

namespace FractalSync.PseudoKleinianGeometry

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Orthogonal affine fold, spherical inversion, and Julia translation. -/
def branchMap (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ) (x : E) : E :=
  EuclideanGeometry.inversion (0 : E) R (Q x + t) + C

/-- Explicit inverse of the extended branch formula. -/
def inverseBranch (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ) (z : E) : E :=
  Q.symm (EuclideanGeometry.inversion (0 : E) R (z - C) - t)

/-- Exact branch inverse, with nonzero inversion radius. -/
theorem branchMap_inverseBranch (Q : E ≃ₗᵢ[ℝ] E) (t C : E)
    {R : ℝ} (hR : R ≠ 0) (z : E) :
    branchMap Q t C R (inverseBranch Q t C R z) = z := by
  simp [branchMap, inverseBranch, EuclideanGeometry.inversion_inversion (0 : E) hR]

/-- The opposite inverse identity for the extended formula. -/
theorem inverseBranch_branchMap (Q : E ≃ₗᵢ[ℝ] E) (t C : E)
    {R : ℝ} (hR : R ≠ 0) (x : E) :
    inverseBranch Q t C R (branchMap Q t C R x) = x := by
  simp [branchMap, inverseBranch, EuclideanGeometry.inversion_inversion (0 : E) hR]

/-- The actual Fréchet derivative is scale times the two orthogonal factors. -/
theorem hasFDerivAt_branchMap (Q : E ≃ₗᵢ[ℝ] E) (t C : E)
    (R : ℝ) {x : E} (hx : Q x + t ≠ 0) :
    HasFDerivAt (branchMap Q t C R)
      (((R / ‖Q x + t‖) ^ 2 •
        ((ℝ ∙ (Q x + t))ᗮ.reflection : E →L[ℝ] E)).comp
          (Q.toContinuousLinearEquiv : E →L[ℝ] E)) x := by
  simpa +unfoldPartialApp [branchMap] using
    ((EuclideanGeometry.hasFDerivAt_inversion (R := R) hx).comp x
      (Q.toContinuousLinearEquiv.hasFDerivAt.add_const t)).add_const C

/-- Every tangent direction has exactly the same local scale factor. -/
theorem norm_fderiv_branchMap (Q : E ≃ₗᵢ[ℝ] E) (t C : E)
    (R : ℝ) {x : E} (hx : Q x + t ≠ 0) (v : E) :
    ‖fderiv ℝ (branchMap Q t C R) x v‖ =
      (R / ‖Q x + t‖) ^ 2 * ‖v‖ := by
  rw [(hasFDerivAt_branchMap Q t C R hx).fderiv]
  simp [norm_smul, Real.norm_eq_abs, div_pow]

/-- Actual derivative of the inverse branch, with the orthogonal factors reversed. -/
theorem hasFDerivAt_inverseBranch (Q : E ≃ₗᵢ[ℝ] E) (t C : E)
    (R : ℝ) {z : E} (hz : z - C ≠ 0) :
    HasFDerivAt (inverseBranch Q t C R)
      ((Q.symm.toContinuousLinearEquiv : E →L[ℝ] E).comp
        ((R / ‖z - C‖) ^ 2 •
          ((ℝ ∙ (z - C))ᗮ.reflection : E →L[ℝ] E))) z := by
  simpa +unfoldPartialApp [inverseBranch, Function.comp_def] using
    Q.symm.toContinuousLinearEquiv.hasFDerivAt.comp z
      (((EuclideanGeometry.hasFDerivAt_inversion (R := R) hz).comp z
        ((hasFDerivAt_id z).sub_const C)).sub_const t)

/-- Exact local scale of the inverse formula, off its center. -/
theorem norm_fderiv_inverseBranch (Q : E ≃ₗᵢ[ℝ] E) (t C : E)
    (R : ℝ) {z : E} (hz : z - C ≠ 0) (v : E) :
    ‖fderiv ℝ (inverseBranch Q t C R) z v‖ =
      (R / ‖z - C‖) ^ 2 * ‖v‖ := by
  rw [(hasFDerivAt_inverseBranch Q t C R hz).fderiv]
  simp [norm_smul, Real.norm_eq_abs, div_pow]

/-- The scale of the inverse at the forward image is the reciprocal forward scale. -/
theorem inverse_scale_at_image (Q : E ≃ₗᵢ[ℝ] E) (t C : E)
    {R : ℝ} (hR : R ≠ 0) {x : E} (hx : Q x + t ≠ 0) :
    (R / ‖branchMap Q t C R x - C‖) ^ 2 =
      1 / (R / ‖Q x + t‖) ^ 2 := by
  have hnorm : ‖EuclideanGeometry.inversion (0 : E) R (Q x + t)‖ =
      R ^ 2 / ‖Q x + t‖ := by
    simpa using EuclideanGeometry.dist_inversion_center (0 : E) (Q x + t) R
  simp only [branchMap, add_sub_cancel_right, hnorm, div_pow]
  field_simp [hR, norm_ne_zero_iff.mpr hx]

/-- Literal real inversion formula with the shader's positive size parameter. -/
theorem branchMap_sqrt_size (Q : E ≃ₗᵢ[ℝ] E) (t C : E)
    {K : ℝ} (hK : 0 ≤ K) (x : E) :
    branchMap Q t C (Real.sqrt K) x =
      (K / ‖Q x + t‖ ^ 2) • (Q x + t) + C := by
  simp [branchMap, EuclideanGeometry.inversion, div_pow, Real.sq_sqrt hK]

end

end FractalSync.PseudoKleinianGeometry
