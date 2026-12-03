import FractalSync.RecursiveAddressMetric
import FractalSync.BinaryRecursiveGeometry
import Mathlib.Analysis.Complex.Trigonometric

/-!
# One normalization for binary structure and address derivative energy

The topology modules use `Complex × Real`; the metric modules use three real
coordinates with an explicit Euclidean dot product. This bridge identifies
their actual generation coefficients at `zeta = r exp(i theta)` without
identifying the default product max-norm with Euclidean distance.
-/

namespace FractalSync.BinaryMetricCoordinates

open scoped Matrix BigOperators
open FractalSync.RecursiveAddressMetric

/-- The scale/twist parameter of the proposed binary family. -/
noncomputable def spiralParameter (r theta : ℝ) : ℂ :=
  (r : ℂ) * Complex.exp ((theta : ℂ) * Complex.I)

/-- Cartesian coordinates, without attaching the product's default norm. -/
noncomputable def coordinates (p : ℂ × ℝ) : Fin 3 → ℝ :=
  ![p.1.re, p.1.im, p.2]

/-- The planar contraction magnitude is exactly the absolute radial scale. -/
theorem norm_spiralParameter (r theta : ℝ) : ‖spiralParameter r theta‖ = |r| := by
  simp [spiralParameter, Complex.norm_exp]

/-- The actual complex power agrees with radial scaling and multiplied phase. -/
theorem spiralParameter_pow (n : ℕ) (r theta : ℝ) :
    spiralParameter r theta ^ n =
      (r ^ n : ℝ) * Complex.exp (((n : ℝ) * theta : ℝ) * Complex.I) := by
  simp [spiralParameter, mul_pow, ← Complex.exp_nat_mul, mul_assoc]

/-- Complex polar coordinates and the explicit real phase vector agree. -/
theorem coordinates_phase (radius phi : ℝ) :
    coordinates ((radius : ℂ) * Complex.exp ((phi : ℂ) * Complex.I), radius) =
      radius • phaseDirection phi := by
  ext i
  fin_cases i <;> simp [phaseDirection, coordinates]

/-- The Cartesian metric coefficient is exactly the corresponding positive
generation of the complex/axial address family. -/
theorem coefficient_coordinates (n : ℕ) (r theta : ℝ) :
    coefficient n r theta =
      coordinates (spiralParameter r theta ^ (n + 1), r ^ (n + 1)) := by
  rw [spiralParameter_pow]
  simpa only [coefficient, Nat.cast_add, Nat.cast_one] using
    (coordinates_phase (r ^ (n + 1)) (((n + 1 : ℕ) : ℝ) * theta)).symm

/-- The whole finite signed address uses the same complex/axial powers as the
structural model. Signs may be arbitrary real weights in this identity. -/
theorem finiteAddress_coordinates (N : ℕ) (sign : Fin N → ℝ) (r theta : ℝ) :
    finiteAddress N sign r theta = coordinates
      (∑ i : Fin N, (sign i : ℂ) * spiralParameter r theta ^ (i.val + 1),
       ∑ i : Fin N, sign i * r ^ (i.val + 1)) := by
  simp only [finiteAddress, coefficient_coordinates]
  ext j
  fin_cases j <;> simp [coordinates]

/-- The metric uses Euclidean coordinate energy, explicitly the sum of the
complex norm square and axial square, regardless of the product norm instance. -/
theorem coordinates_energy (z : ℂ) (w : ℝ) :
    coordinates (z, w) ⬝ᵥ coordinates (z, w) = ‖z‖ ^ 2 + w ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply]
  simp [coordinates, pow_two]
  ring

end FractalSync.BinaryMetricCoordinates
