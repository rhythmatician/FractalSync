import FractalSync.JuliaOrbitCertificate
import Mathlib.Algebra.Polynomial.Eval.Degree
import Mathlib.Algebra.Polynomial.Div
import Mathlib.Algebra.Polynomial.Bivariate

/-!
# Polynomial error bounds for actual finite Julia iterates

The coefficient norm bounds a polynomial on the complex unit disk. Explicit
discarded polynomials then supply a finite truncation-error recurrence for
the original quadratic map. All arithmetic in this module is exact; numerical
coefficient construction and evaluation need their own rounding bounds.
-/

namespace FractalSync.JuliaPolynomialBlock

open FractalSync.PeriodTwoAttachment (quadratic)
open scoped BigOperators

noncomputable section

/-- Sum of coefficient magnitudes, used on the closed complex unit disk. -/
def coefficientBound (p : Polynomial ℂ) : ℝ :=
  ∑ j ∈ p.support, ‖p.coeff j‖

/-- The coefficient norm controls the actual polynomial on the unit disk. -/
theorem norm_eval_le (p : Polynomial ℂ) (x : ℂ) (hx : ‖x‖ ≤ 1) :
    ‖p.eval x‖ ≤ coefficientBound p := by
  rw [Polynomial.eval_eq_sum, Polynomial.sum_def]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  simpa only [norm_mul, norm_pow, mul_one] using
    mul_le_mul_of_nonneg_left (pow_le_one₀ (norm_nonneg x) hx) (norm_nonneg (p.coeff j))

/-- Nonnegativity is independent of the point where the polynomial is used. -/
theorem coefficientBound_nonneg (p : Polynomial ℂ) : 0 ≤ coefficientBound p := by
  exact Finset.sum_nonneg fun _ _ => norm_nonneg _

/-- Keep exponents below `d` by division by the monomial `X^d`. -/
def keep (d : ℕ) (p : Polynomial ℂ) : Polynomial ℂ := p %ₘ Polynomial.X ^ d

/-- The discarded polynomial after removing its common factor `X^d`. -/
def discarded (d : ℕ) (p : Polynomial ℂ) : Polynomial ℂ := p /ₘ Polynomial.X ^ d

/-- Keeping and discarding are an exact identity, at every complex input. -/
theorem split_eval (d : ℕ) (p : Polynomial ℂ) (x : ℂ) :
    p.eval x = (keep d p).eval x + x ^ d * (discarded d p).eval x := by
  have h := Polynomial.modByMonic_add_div p (Polynomial.monic_X.pow d)
  simpa [keep, discarded] using (congrArg (Polynomial.eval x) h).symm

/-- Truncated polynomial iterates, starting from an arbitrary polynomial. -/
def approximation (c : ℂ) (d : ℕ) (p₀ : Polynomial ℂ) : ℕ → Polynomial ℂ
  | 0 => p₀
  | n + 1 => keep d (approximation c d p₀ n ^ 2 + Polynomial.C c)

/-- Exact factored residual of the finite approximation. -/
def remainder (c : ℂ) (d : ℕ) (p₀ : Polynomial ℂ) : ℕ → ℂ → ℂ
  | 0, _ => 0
  | n + 1, x =>
      (discarded d (approximation c d p₀ n ^ 2 + Polynomial.C c)).eval x +
      2 * (approximation c d p₀ n).eval x * remainder c d p₀ n x +
      x ^ d * remainder c d p₀ n x ^ 2

/-- The polynomial and factored residual equal the actual original iterate. -/
theorem iterate_eq (c : ℂ) (d : ℕ) (p₀ : Polynomial ℂ) (n : ℕ) (x : ℂ) :
    ((quadratic c)^[n]) (p₀.eval x) =
      (approximation c d p₀ n).eval x + x ^ d * remainder c d p₀ n x := by
  induction n with
  | zero => simp [approximation, remainder]
  | succ n ih =>
      rw [Function.iterate_succ_apply', ih]
      have h := split_eval d (approximation c d p₀ n ^ 2 + Polynomial.C c) x
      simp only [Polynomial.eval_add, Polynomial.eval_pow, Polynomial.eval_C] at h
      dsimp only [quadratic, approximation, remainder]
      linear_combination h

/-- The explicit coefficient-tail recurrence on the unit disk. -/
def remainderBound (c : ℂ) (d : ℕ) (p₀ : Polynomial ℂ) : ℕ → ℝ
  | 0 => 0
  | n + 1 =>
      coefficientBound (discarded d (approximation c d p₀ n ^ 2 + Polynomial.C c)) +
      2 * coefficientBound (approximation c d p₀ n) * remainderBound c d p₀ n +
      remainderBound c d p₀ n ^ 2

/-- The majorant is nonnegative independently of the evaluation point. -/
theorem remainderBound_nonneg (c : ℂ) (d : ℕ) (p₀ : Polynomial ℂ) (n : ℕ) :
    0 ≤ remainderBound c d p₀ n := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
      dsimp only [remainderBound]
      exact add_nonneg (add_nonneg (coefficientBound_nonneg _)
        (mul_nonneg (mul_nonneg (by norm_num) (coefficientBound_nonneg _)) ih))
        (sq_nonneg _)

/-- One residual step, retaining the factor that vanishes at the origin. -/
theorem remainder_step_norm_le (t p e x : ℂ) (d : ℕ) (T S E : ℝ)
    (ht : ‖t‖ ≤ T) (hp : ‖p‖ ≤ S) (he : ‖e‖ ≤ E) (hx : ‖x‖ ≤ 1) :
    ‖t + 2 * p * e + x ^ d * e ^ 2‖ ≤ T + 2 * S * E + E ^ 2 := by
  calc
    _ ≤ ‖t‖ + ‖2 * p * e‖ + ‖x ^ d * e ^ 2‖ :=
      (norm_add_le _ _).trans (add_le_add_right (norm_add_le _ _) _)
    _ ≤ T + 2 * S * E + E ^ 2 := by
      simp only [norm_mul, norm_pow, Complex.norm_two]
      have hS : 0 ≤ S := (norm_nonneg p).trans hp
      suffices h : ‖t‖ + 2 * ‖p‖ * ‖e‖ + ‖x‖ ^ d * ‖e‖ ^ 2 ≤
          T + 2 * S * E + 1 * E ^ 2 by simpa only [one_mul] using h
      gcongr
      exact pow_le_one₀ (norm_nonneg x) hx

/-- The computable coefficient recurrence bounds the exact factored residual. -/
theorem norm_remainder_le (c : ℂ) (d : ℕ) (p₀ : Polynomial ℂ) (n : ℕ)
    (x : ℂ) (hx : ‖x‖ ≤ 1) :
    ‖remainder c d p₀ n x‖ ≤ remainderBound c d p₀ n := by
  induction n with
  | zero => simp [remainder, remainderBound]
  | succ n ih =>
      exact remainder_step_norm_le _ _ _ x d _ _ _ (norm_eval_le _ x hx)
        (norm_eval_le _ x hx) ih hx

/-- Actual finite-orbit error retains the small factor `|x|^d`. -/
theorem iterate_error_le (c : ℂ) (d : ℕ) (p₀ : Polynomial ℂ) (n : ℕ)
    (x : ℂ) (hx : ‖x‖ ≤ 1) :
    ‖((quadratic c)^[n]) (p₀.eval x) - (approximation c d p₀ n).eval x‖ ≤
      ‖x‖ ^ d * remainderBound c d p₀ n := by
  rw [iterate_eq, add_sub_cancel_left, norm_mul, norm_pow]
  exact mul_le_mul_of_nonneg_left (norm_remainder_le c d p₀ n x hx) (by positivity)

/-- The normalized first iterate uses `x = (z/r)^2`. -/
def initialPolynomial (c r : ℂ) : Polynomial ℂ :=
  Polynomial.C c + Polynomial.C (r ^ 2) * Polynomial.X

/-- Squared coordinates preserve the exact original first iterate. -/
theorem initialPolynomial_eval (c r z : ℂ) (hr : r ≠ 0) :
    (initialPolynomial c r).eval ((z / r) ^ 2) = quadratic c z := by
  simp only [initialPolynomial, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_C, Polynomial.eval_X, quadratic]
  field_simp
  exact add_comm _ _

/-- Physical Julia error on a normalized spatial disk, after `n+1` steps. -/
theorem julia_error_le (c r z : ℂ) (hr : r ≠ 0) (d n : ℕ)
    (hz : ‖(z / r) ^ 2‖ ≤ 1) :
    ‖((quadratic c)^[n + 1]) z -
        (approximation c d (initialPolynomial c r) n).eval ((z / r) ^ 2)‖ ≤
      ‖z / r‖ ^ (2 * d) * remainderBound c d (initialPolynomial c r) n := by
  have h := iterate_error_le c d (initialPolynomial c r) n ((z / r) ^ 2) hz
  simpa only [initialPolynomial_eval c r z hr, norm_pow, ← pow_mul,
    Function.iterate_succ_apply] using h

/-- The physical radius condition implies eligibility for the unit-disk bound. -/
theorem squared_coordinate_le_one (r z : ℂ) (hr : r ≠ 0) (hz : ‖z‖ ≤ ‖r‖) :
    ‖(z / r) ^ 2‖ ≤ 1 := by
  rw [norm_pow, norm_div]
  exact pow_le_one₀ (div_nonneg (norm_nonneg z) (norm_nonneg r))
    ((div_le_one₀ (norm_pos_iff.mpr hr)).mpr hz)

/-- Sum of magnitudes of every coefficient of a two-variable polynomial. -/
def bivariateCoefficientBound (p : Polynomial (Polynomial ℂ)) : ℝ :=
  ∑ j ∈ p.support, coefficientBound (p.coeff j)

/-- A two-variable coefficient bound holds on the entire closed unit bidisk. -/
theorem norm_evalEval_le (p : Polynomial (Polynomial ℂ)) (x u : ℂ)
    (hx : ‖x‖ ≤ 1) (hu : ‖u‖ ≤ 1) :
    ‖p.evalEval x u‖ ≤ bivariateCoefficientBound p := by
  rw [Polynomial.evalEval, Polynomial.eval_eq_sum (p := p), Polynomial.sum_def,
    Polynomial.eval_finset_sum]
  simp only [Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_C]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  calc
    _ ≤ ‖(p.coeff j).eval x‖ * 1 := by
      simpa only [norm_mul, norm_pow] using mul_le_mul_of_nonneg_left
        (pow_le_one₀ (norm_nonneg u) hu) (norm_nonneg ((p.coeff j).eval x))
    _ ≤ coefficientBound (p.coeff j) := by
      simpa only [mul_one] using norm_eval_le (p.coeff j) x hx

/-- The bidisk majorant of an initial enclosure and explicit local defects of
a polynomial sequence. -/
def bivariateErrorBound (q : Polynomial (Polynomial ℂ))
    (p : ℕ → Polynomial (Polynomial ℂ)) (E₀ : ℝ) : ℕ → ℝ
  | 0 => E₀
  | n + 1 =>
      bivariateCoefficientBound (p n ^ 2 + q - p (n + 1)) +
      2 * bivariateCoefficientBound (p n) * bivariateErrorBound q p E₀ n +
      bivariateErrorBound q p E₀ n ^ 2

/-- Polynomial coefficient defects bound the actual finite parameter-family
orbit from an enclosed initial state. Both `x` and `u`, hence `q(x,u)`, stay
fixed during each orbit. -/
theorem bivariate_iterate_error_le (q : Polynomial (Polynomial ℂ))
    (p : ℕ → Polynomial (Polynomial ℂ)) (n : ℕ) (x u w : ℂ) (E₀ : ℝ)
    (hx : ‖x‖ ≤ 1) (hu : ‖u‖ ≤ 1) (h0 : ‖w - (p 0).evalEval x u‖ ≤ E₀) :
    ‖((quadratic (q.evalEval x u))^[n]) w -
        (p n).evalEval x u‖ ≤ bivariateErrorBound q p E₀ n := by
  induction n with
  | zero => exact h0
  | succ n ih =>
      rw [Function.iterate_succ_apply']
      have hdefect := norm_evalEval_le (p n ^ 2 + q - p (n + 1)) x u hx hu
      rw [Polynomial.evalEval_sub, Polynomial.evalEval_add, Polynomial.evalEval_pow] at hdefect
      have hstep := FractalSync.JuliaOrbitCertificate.scaledStep_error_le
        (q.evalEval x u) 1 _ _ _ _ _ _ (norm_evalEval_le (p n) x u hx hu) ih
        (by simpa only [FractalSync.JuliaOrbitCertificate.scaledStep, div_one, one_mul]
          using hdefect)
      simpa only [FractalSync.JuliaOrbitCertificate.scaledStep, quadratic,
        norm_one, div_one, one_mul, bivariateErrorBound,
        add_assoc, add_left_comm, add_comm] using hstep

/-- A parameter polynomial represents one fixed `c₀+h*u` per orbit. -/
def parameterPolynomial (c₀ h : ℂ) : Polynomial (Polynomial ℂ) :=
  Polynomial.CC c₀ + Polynomial.CC h * Polynomial.X

theorem parameterPolynomial_eval (c₀ h x u : ℂ) :
    (parameterPolynomial c₀ h).evalEval x u = c₀ + h * u := by
  simp [parameterPolynomial]

/-- Spatial and parameter tails can keep separate vanishing factors. Here
`v` and `w` can be `x^(m+1)` and `u^(p+1)` respectively. -/
theorem split_remainder_step (c p p' v w a b t₁ t₂ : ℂ)
    (ht : p ^ 2 + c = p' + v * t₁ + w * t₂) :
    quadratic c (p + v * a + w * b) =
      p' + v * (t₁ + (2 * p + v * a + w * b) * a) +
        w * (t₂ + (2 * p + v * a + w * b) * b) := by
  dsimp only [quadratic]
  linear_combination ht

/-- A split residual has the sharper pointwise bound, before replacing the
two vanishing factors by one. -/
theorem split_remainder_norm_le (v w a b : ℂ) (A B : ℝ)
    (ha : ‖a‖ ≤ A) (hb : ‖b‖ ≤ B) :
    ‖v * a + w * b‖ ≤ ‖v‖ * A + ‖w‖ * B := by
  calc
    _ ≤ ‖v * a‖ + ‖w * b‖ := norm_add_le _ _
    _ ≤ _ := by
      simpa only [norm_mul] using
        add_le_add (mul_le_mul_of_nonneg_left ha (norm_nonneg v))
          (mul_le_mul_of_nonneg_left hb (norm_nonneg w))

/-- Each part of the split remainder has an explicit propagated bound. -/
theorem remainder_part_norm_le (t p e a : ℂ) (T S E A : ℝ)
    (ht : ‖t‖ ≤ T) (hp : ‖p‖ ≤ S) (he : ‖e‖ ≤ E) (ha : ‖a‖ ≤ A) :
    ‖t + (2 * p + e) * a‖ ≤ T + (2 * S + E) * A := by
  calc
    _ ≤ ‖t‖ + ‖2 * p + e‖ * ‖a‖ := by
      simpa only [norm_mul] using norm_add_le t ((2 * p + e) * a)
    _ ≤ ‖t‖ + (2 * ‖p‖ + ‖e‖) * ‖a‖ := by
      gcongr
      simpa only [norm_mul, Complex.norm_two] using norm_add_le (2 * p) e
    _ ≤ _ := by
      gcongr
      linarith [norm_nonneg p, norm_nonneg e]

/-- The two factors yield the parameter probe's separate scalar recurrences. -/
theorem split_remainder_bounds (p v w a b t₁ t₂ : ℂ) (S A B T₁ T₂ : ℝ)
    (hp : ‖p‖ ≤ S) (hv : ‖v‖ ≤ 1) (hw : ‖w‖ ≤ 1)
    (ha : ‖a‖ ≤ A) (hb : ‖b‖ ≤ B) (ht₁ : ‖t₁‖ ≤ T₁) (ht₂ : ‖t₂‖ ≤ T₂) :
    ‖t₁ + (2 * p + v * a + w * b) * a‖ ≤ T₁ + (2 * S + A + B) * A ∧
      ‖t₂ + (2 * p + v * a + w * b) * b‖ ≤ T₂ + (2 * S + A + B) * B := by
  have hA : 0 ≤ A := (norm_nonneg a).trans ha
  have hB : 0 ≤ B := (norm_nonneg b).trans hb
  have he : ‖v * a + w * b‖ ≤ A + B := by
    calc
      _ ≤ ‖v‖ * A + ‖w‖ * B := split_remainder_norm_le v w a b A B ha hb
      _ ≤ 1 * A + 1 * B := by gcongr
      _ = A + B := by simp only [one_mul]
  simpa only [add_assoc] using
    And.intro (remainder_part_norm_le t₁ p (v * a + w * b) a T₁ S (A + B) A ht₁ hp he ha)
      (remainder_part_norm_le t₂ p (v * a + w * b) b T₂ S (A + B) B ht₂ hp he hb)

/-- Summing the separate bounds recovers the uniform quadratic recurrence. -/
theorem split_bounds_add (S A B T₁ T₂ : ℝ) :
    (T₁ + (2 * S + A + B) * A) + (T₂ + (2 * S + A + B) * B) =
      (T₁ + T₂) + 2 * S * (A + B) + (A + B) ^ 2 := by
  ring

end

end FractalSync.JuliaPolynomialBlock
