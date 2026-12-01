import FractalSync.JuliaEyeDynamics

/-!
# Exact quadratic return expansions at the Julia critical point

Index `n` denotes the `(n + 1)`-st iterate.  The critical value, quadratic
coefficient, and explicit quartic residual belong to the actual iterate of
`z ↦ z² + c`; no assumed local quadratic model is used.  The normalization
below is an exact identity and does not assert conjugacy of Julia sets or
select a useful return index or camera zoom.
-/

namespace FractalSync.JuliaCriticalReturn

open FractalSync.PeriodTwoAttachment (quadratic)
open scoped BigOperators

noncomputable section

/-- Critical orbit after `n + 1` iterates, so index zero is the value `c`. -/
def criticalOrbit (c : ℂ) (n : ℕ) : ℂ := ((quadratic c)^[n + 1]) 0

/-- Quadratic coefficient of the `(n + 1)`-st iterate at zero. -/
def quadraticCoefficient (c : ℂ) : ℕ → ℂ
  | 0 => 1
  | n + 1 => 2 * criticalOrbit c n * quadraticCoefficient c n

/-- Explicit residual after removing the constant and quadratic terms. -/
def quarticRemainder (c : ℂ) : ℕ → ℂ → ℂ
  | 0, _ => 0
  | n + 1, z =>
      quadraticCoefficient c n ^ 2 +
      2 * criticalOrbit c n * quarticRemainder c n z +
      2 * quadraticCoefficient c n * z ^ 2 * quarticRemainder c n z +
      z ^ 4 * quarticRemainder c n z ^ 2

/-- The fourth-order coefficient is the explicit residual evaluated at zero. -/
def quarticCoefficient (c : ℂ) (n : ℕ) : ℂ := quarticRemainder c n 0

@[simp] theorem criticalOrbit_zero (c : ℂ) : criticalOrbit c 0 = c := by
  simp [criticalOrbit, quadratic]

@[simp] theorem criticalOrbit_succ (c : ℂ) (n : ℕ) :
    criticalOrbit c (n + 1) = criticalOrbit c n ^ 2 + c := by
  simp only [criticalOrbit, Function.iterate_succ_apply', quadratic]

/-- Exact expansion of the actual positive iterate, including its residual. -/
theorem iterate_eq (c : ℂ) (n : ℕ) (z : ℂ) :
    ((quadratic c)^[n + 1]) z = criticalOrbit c n +
      quadraticCoefficient c n * z ^ 2 + z ^ 4 * quarticRemainder c n z := by
  induction n with
  | zero => simp [quadraticCoefficient, quarticRemainder, quadratic, add_comm]
  | succ n ih =>
      rw [Function.iterate_succ_apply', ih]
      simp only [quadratic, criticalOrbit_succ, quadraticCoefficient, quarticRemainder]
      ring

/-- Rescaling by the actual nonzero quadratic coefficient leaves an explicit
fourth-order error; this is not an assertion of exact quadratic dynamics. -/
theorem normalized_iterate_eq (c : ℂ) (n : ℕ) (w : ℂ)
    (hb : quadraticCoefficient c n ≠ 0) :
    quadraticCoefficient c n * ((quadratic c)^[n + 1]) (w / quadraticCoefficient c n) =
      w ^ 2 + quadraticCoefficient c n * criticalOrbit c n +
      (w ^ 4 / quadraticCoefficient c n ^ 3) *
        quarticRemainder c n (w / quadraticCoefficient c n) := by
  rw [iterate_eq]
  field_simp
  ring

/-- The coefficient is the product of the derivatives along the critical orbit
before the final iterate.  This is a finite identity, not a stability claim. -/
theorem quadraticCoefficient_eq_prod (c : ℂ) (n : ℕ) :
    quadraticCoefficient c n =
      ∏ k ∈ Finset.range n, (2 * criticalOrbit c k) := by
  induction n with
  | zero => simp [quadraticCoefficient]
  | succ n ih => simp [quadraticCoefficient, ih, Finset.prod_range_succ, mul_comm]

/-- Normalization is available exactly when the earlier critical-orbit values
used by this coefficient are nonzero. -/
theorem quadraticCoefficient_ne_zero_iff (c : ℂ) (n : ℕ) :
    quadraticCoefficient c n ≠ 0 ↔ ∀ k < n, criticalOrbit c k ≠ 0 := by
  simp [quadraticCoefficient_eq_prod, Finset.prod_ne_zero_iff]

/-- The next fourth-order coefficient comes from the square of the quadratic
term and twice the product of the constant and fourth-order terms. -/
theorem quarticCoefficient_succ (c : ℂ) (n : ℕ) :
    quarticCoefficient c (n + 1) = quadraticCoefficient c n ^ 2 +
      2 * criticalOrbit c n * quarticCoefficient c n := by
  simp [quarticCoefficient, quarticRemainder]

/-- The explicit residual retains the exact half-turn symmetry. -/
theorem quarticRemainder_neg (c : ℂ) (n : ℕ) (z : ℂ) :
    quarticRemainder c n (-z) = quarticRemainder c n z := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [quarticRemainder, ih]
      ring

/-- A return through the critical point can make this normalization unavailable. -/
theorem quadraticCoefficient_zero_parameter : quadraticCoefficient 0 1 = 0 := by
  simp [quadraticCoefficient]

end

end FractalSync.JuliaCriticalReturn
