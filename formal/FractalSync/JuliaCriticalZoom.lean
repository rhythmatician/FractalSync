import FractalSync.JuliaCriticalReturn

/-!
# Finite-window bounds for critical-centered Julia return maps

These estimates bound the actual quartic remainder on a closed disk. They
provide sufficient finite-window error tests, not a return-selection policy
or a proof that a rendered Julia image is visually self-similar.
-/

namespace FractalSync.JuliaCriticalZoom

open FractalSync.PeriodTwoAttachment (quadratic)
open FractalSync.JuliaCriticalReturn

noncomputable section

/-- A scalar majorant for one step of the exact quartic-remainder recurrence. -/
theorem step_remainder_norm_le (a b v z : ℂ) (r m : ℝ)
    (hz : ‖z‖ ≤ r) (hv : ‖v‖ ≤ m) :
    ‖b ^ 2 + 2 * a * v + 2 * b * z ^ 2 * v + z ^ 4 * v ^ 2‖ ≤
      ‖b‖ ^ 2 + 2 * ‖a‖ * m + 2 * ‖b‖ * r ^ 2 * m + r ^ 4 * m ^ 2 := by
  calc
    _ ≤ ‖b ^ 2‖ + ‖2 * a * v‖ + ‖2 * b * z ^ 2 * v‖ + ‖z ^ 4 * v ^ 2‖ := by
      exact (norm_add_le _ _).trans (add_le_add_right
        ((norm_add_le _ _).trans (add_le_add_right (norm_add_le _ _) _)) _)
    _ = ‖b‖ ^ 2 + 2 * ‖a‖ * ‖v‖ + 2 * ‖b‖ * ‖z‖ ^ 2 * ‖v‖ +
        ‖z‖ ^ 4 * ‖v‖ ^ 2 := by
      simp only [Complex.norm_mul, Complex.norm_pow, Complex.norm_two]
    _ ≤ _ := by gcongr

/-- A computable mathematical majorant for the residual on a radius-`r` disk.
It is an exact-real definition, not an IEEE-arithmetic implementation. -/
def remainderMajorant (c : ℂ) : ℕ → ℝ → ℝ
  | 0, _ => 0
  | n + 1, r =>
      ‖quadraticCoefficient c n‖ ^ 2 +
      2 * ‖criticalOrbit c n‖ * remainderMajorant c n r +
      2 * ‖quadraticCoefficient c n‖ * r ^ 2 * remainderMajorant c n r +
      r ^ 4 * remainderMajorant c n r ^ 2

/-- The recurrence controls every residual term on the closed disk. -/
theorem norm_quarticRemainder_le (c : ℂ) (n : ℕ) (r : ℝ) (z : ℂ)
    (hz : ‖z‖ ≤ r) :
    ‖quarticRemainder c n z‖ ≤ remainderMajorant c n r := by
  induction n with
  | zero => simp [quarticRemainder, remainderMajorant]
  | succ n ih =>
      exact step_remainder_norm_le (criticalOrbit c n) (quadraticCoefficient c n)
        (quarticRemainder c n z) z r (remainderMajorant c n r) hz ih

/-- The scalar majorant is nonnegative at every radius, including radius zero. -/
theorem remainderMajorant_nonneg (c : ℂ) (n : ℕ) (r : ℝ) :
    0 ≤ remainderMajorant c n r := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
      dsimp only [remainderMajorant]
      positivity

/-- The actual iterate differs from its constant and quadratic terms by the
explicit fourth-order bound, without discarding higher coefficients. -/
theorem iterate_error_le (c : ℂ) (n : ℕ) (r : ℝ) (z : ℂ)
    (hz : ‖z‖ ≤ r) :
    ‖((quadratic c)^[n + 1]) z -
        (criticalOrbit c n + quadraticCoefficient c n * z ^ 2)‖ ≤
      ‖z‖ ^ 4 * remainderMajorant c n r := by
  rw [iterate_eq, add_sub_cancel_left, norm_mul, norm_pow]
  exact mul_le_mul_of_nonneg_left (norm_quarticRemainder_le c n r z hz) (by positivity)

/-- Sufficient relative-to-quadratic error factor on the normalized window. -/
def relativeErrorBound (c : ℂ) (n : ℕ) (r : ℝ) : ℝ :=
  r ^ 2 * remainderMajorant c n r / ‖quadraticCoefficient c n‖

/-- A finite-window guarantee for the actual normalized return. The factor is
relative to the quadratic term, not a distance between Julia sets. -/
theorem normalized_error_le (c : ℂ) (n : ℕ) (r : ℝ) (w : ℂ)
    (hb : quadraticCoefficient c n ≠ 0)
    (hw : ‖w / quadraticCoefficient c n‖ ≤ r) :
    ‖quadraticCoefficient c n * ((quadratic c)^[n + 1])
        (w / quadraticCoefficient c n) -
        (w ^ 2 + quadraticCoefficient c n * criticalOrbit c n)‖ ≤
      relativeErrorBound c n r * ‖w‖ ^ 2 := by
  rw [normalized_iterate_eq c n w hb, add_sub_cancel_left,
    norm_mul, norm_div, norm_pow, norm_pow]
  refine (mul_le_mul_of_nonneg_left
    (norm_quarticRemainder_le c n r (w / quadraticCoefficient c n) hw)
    (by positivity : 0 ≤ ‖w‖ ^ 4 / ‖quadraticCoefficient c n‖ ^ 3)).trans ?_
  have hbn : 0 < ‖quadraticCoefficient c n‖ := norm_pos_iff.mpr hb
  have hM := remainderMajorant_nonneg c n r
  calc
    _ = ‖w / quadraticCoefficient c n‖ ^ 2 *
        (remainderMajorant c n r / ‖quadraticCoefficient c n‖ * ‖w‖ ^ 2) := by
      rw [norm_div]
      field_simp
    _ ≤ r ^ 2 *
        (remainderMajorant c n r / ‖quadraticCoefficient c n‖ * ‖w‖ ^ 2) := by gcongr
    _ = _ := by
      dsimp only [relativeErrorBound]
      ring

/-- An accepted scalar certificate supplies the requested error tolerance on
every point of the normalized disk; choosing that tolerance remains policy. -/
theorem normalized_error_le_of_bound (c : ℂ) (n : ℕ) (r ε : ℝ) (w : ℂ)
    (hb : quadraticCoefficient c n ≠ 0)
    (hw : ‖w / quadraticCoefficient c n‖ ≤ r)
    (hε : relativeErrorBound c n r ≤ ε) :
    ‖quadraticCoefficient c n * ((quadratic c)^[n + 1])
        (w / quadraticCoefficient c n) -
        (w ^ 2 + quadraticCoefficient c n * criticalOrbit c n)‖ ≤
      ε * ‖w‖ ^ 2 := by
  exact (normalized_error_le c n r w hb hw).trans
    (mul_le_mul_of_nonneg_right hε (sq_nonneg ‖w‖))

end

end FractalSync.JuliaCriticalZoom
