import FractalSync.JuliaCantorRegion
import FractalSync.QuadraticJuliaEscape

/-!
# Certified enclosures of every bounded quadratic orbit

The radius-two escape theorem and two polynomial norm identities enclose the
entire filled Julia set in the common inverse rectangle. Its points also have
modulus at least `2/3`, giving uniform expansion for every actual orbit.
-/

namespace FractalSync.JuliaCantorRectangle

open Set
open FractalSync.QuadraticJuliaSet

theorem abs_re_le_one_of_mem_filledJulia {c z : ℂ}
    (hc : c ∈ parameterPatch) (hz : z ∈ filledJulia c) : |z.re| ≤ 1 := by
  have hstep : ‖quadratic c z‖ ≤ 2 := norm_le_two_of_mem_filledJulia
    (norm_parameter_lt_two hc).le ((quadratic_mem_filledJulia_iff c z).mpr hz)
  have heq : z ^ 2 + (c.re : ℂ) = quadratic c z - (c.im : ℂ) * Complex.I :=
    Complex.ext (by simp [quadratic]) (by simp [quadratic])
  have htriangle : ‖z ^ 2 + (c.re : ℂ)‖ ≤ ‖quadratic c z‖ + |c.im| := by
    simpa only [heq, norm_mul, Complex.norm_real, Real.norm_eq_abs,
      Complex.norm_I, mul_one] using norm_sub_le (quadratic c z) ((c.im : ℂ) * Complex.I)
  have hnorm : ‖z ^ 2 + (c.re : ℂ)‖ ≤ 17 / 8 := by linarith [hc.2.2]
  have hidentity : ‖z ^ 2 + (c.re : ℂ)‖ ^ 2 =
      (z.re ^ 2 + z.im ^ 2 - c.re) ^ 2 + 4 * c.re * z.re ^ 2 := by
    rw [Complex.sq_norm]
    simp only [Complex.normSq_apply, pow_two, Complex.add_re,
      Complex.add_im, Complex.ofReal_re, Complex.ofReal_im, Complex.mul_re,
      Complex.mul_im, add_zero]
    ring
  apply (sq_le_one_iff_abs_le_one z.re).mp
  nlinarith [sq_nonneg (z.re ^ 2 + z.im ^ 2 - c.re),
    mul_nonneg (sub_nonneg.mpr hc.1) (sq_nonneg z.re),
    norm_nonneg (z ^ 2 + (c.re : ℂ))]

theorem abs_im_le_seven_quarters_of_mem_filledJulia {c z : ℂ}
    (hc : c ∈ parameterPatch) (hz : z ∈ filledJulia c) : |z.im| ≤ 7 / 4 := by
  have hw := (quadratic_mem_filledJulia_iff c z).mpr hz
  have hre := abs_le.mp (abs_re_le_one_of_mem_filledJulia hc hw)
  have him := abs_le.mp ((Complex.abs_im_le_norm (quadratic c z)).trans
    (norm_le_two_of_mem_filledJulia (norm_parameter_lt_two hc).le hw))
  simp only [quadratic, Complex.add_re, Complex.add_im] at hre him
  have hre_sq : (z ^ 2).re ^ 2 ≤ (21 / 8 : ℝ) ^ 2 :=
    sq_le_sq' (by linarith [hc.2.1, hre.1]) (by linarith [hc.1, hre.2])
  have him_sq : (z ^ 2).im ^ 2 ≤ (17 / 8 : ℝ) ^ 2 :=
    sq_le_sq' (by linarith [(abs_le.mp hc.2.2).2, him.1])
      (by linarith [(abs_le.mp hc.2.2).1, him.2])
  have hnormsq : ‖z ^ 2‖ ^ 2 = (z ^ 2).re ^ 2 + (z ^ 2).im ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_apply]
    ring
  have hnorm : ‖z ^ 2‖ ≤ 7 / 2 := by nlinarith [norm_nonneg (z ^ 2)]
  simp only [norm_pow, Complex.sq_norm, Complex.normSq_apply] at hnorm
  simp only [pow_two, Complex.mul_re] at hre
  exact abs_le_of_sq_le_sq (by nlinarith [hc.2.1, hre.1]) (by norm_num)

/-- The entire bounded-orbit set lies in the inverse domain, not merely a
finite collection of sampled points. -/
theorem filledJulia_subset_inverseDomain {c : ℂ} (hc : c ∈ parameterPatch) :
    filledJulia c ⊆ inverseDomain := by
  intro z hz
  exact ⟨abs_re_le_one_of_mem_filledJulia hc hz,
    abs_im_le_seven_quarters_of_mem_filledJulia hc hz⟩

theorem norm_lower_of_mem_filledJulia {c z : ℂ}
    (hc : c ∈ parameterPatch) (hz : z ∈ filledJulia c) : (2 / 3 : ℝ) ≤ ‖z‖ := by
  have hre := (abs_le.mp (abs_re_le_one_of_mem_filledJulia hc
    ((quadratic_mem_filledJulia_iff c z).mpr hz))).2
  simp only [quadratic, Complex.add_re, pow_two, Complex.mul_re] at hre
  nlinarith [hc.1, Complex.sq_norm z, Complex.normSq_apply z, sq_nonneg z.re,
    norm_nonneg z]

/-- The real parameter coordinate supplies a sharper varying radial bound. -/
theorem sqrt_re_sub_one_le_norm {c z : ℂ}
    (hc : c ∈ parameterPatch) (hz : z ∈ filledJulia c) :
    Real.sqrt (c.re - 1) ≤ ‖z‖ := by
  refine Real.sqrt_le_iff.mpr ⟨norm_nonneg z, ?_⟩
  have hre := (abs_le.mp (abs_re_le_one_of_mem_filledJulia hc
    ((quadratic_mem_filledJulia_iff c z).mpr hz))).2
  simp only [quadratic, Complex.add_re, pow_two, Complex.mul_re] at hre
  nlinarith [Complex.sq_norm z, Complex.normSq_apply z, sq_nonneg z.re]

theorem half_lt_sqrt_re_sub_one {c : ℂ} (hc : c ∈ parameterPatch) :
    (1 / 2 : ℝ) < Real.sqrt (c.re - 1) := by
  apply (Real.lt_sqrt (by norm_num : (0 : ℝ) ≤ 1 / 2)).mpr
  linarith [hc.1]

/-- The critical orbit is unbounded throughout the certified parameter patch. -/
theorem zero_not_mem_filledJulia {c : ℂ} (hc : c ∈ parameterPatch) :
    (0 : ℂ) ∉ filledJulia c := by
  intro hz
  have h := norm_lower_of_mem_filledJulia hc hz
  norm_num at h

end FractalSync.JuliaCantorRectangle
