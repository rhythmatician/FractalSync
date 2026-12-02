import FractalSync.JuliaEyeDynamics
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Spectral geometry of the Julia scale/turn response (#271)

A marked simple, nonzero fixed-point multiplier supplies a local complex
coordinate via the negative logarithm. Its differential is multiplication by
one complex number. The real response is consequently a scaled rotation, not
a matrix whose two real effect headings are generally eigenvectors.

All the matrices and headings below use Euclidean Cartesian coordinates.
`JuliaEffectMetric` handles the pullback of the mechanical Map Surface metric.
These are exact analytic observables, not statements about finite rendered
landmarks, pixel motion, or floating-point execution.
-/

namespace FractalSync.JuliaEffectSpectrum

open Filter Topology ComplexConjugate
open FractalSync.PeriodTwoAttachment (quadratic)
open FractalSync.JuliaEyeDynamics (fixedPoint_branch_derivative)

noncomputable section

/-- The fixed-point multiplier is the complex derivative of the Julia map. -/
theorem fixedPoint_linearization (c p : ℂ) :
    HasDerivAt (quadratic c) (2 * p) p := by
  change HasDerivAt (fun z : ℂ => z ^ 2 + c) (2 * p) p
  simpa using ((hasDerivAt_id p).pow 2).add_const c

/-- The multiplier parameter polynomial already used for the main cardioid. -/
def parameterFromMultiplier (m : ℂ) : ℂ := MainCardioidRuler.parameter m

theorem parameterFromMultiplier_fixed (m : ℂ) :
    quadratic (parameterFromMultiplier m) (m / 2) = m / 2 :=
  MainCardioidRuler.fixedPoint m

/-- The derivative of the negative logarithm of the marked multiplier. -/
def inverseLogResponse (m : ℂ) : ℂ := -2 / (m * (1 - m))

theorem inverseLogResponse_ne_zero {m : ℂ} (hm : m ≠ 0) (hs : 1 - m ≠ 0) :
    inverseLogResponse m ≠ 0 := by
  exact div_ne_zero (by norm_num) (mul_ne_zero hm hs)

/-- Centering the logarithm at the current multiplier avoids an artificial
principal-angle seam, including at a negative real nonzero multiplier.
The real and imaginary parts give changes in inverse-return log scale and turn.
The fixed-point branch must be differentiable in a neighborhood of c. -/
theorem centered_inverseLog_derivative {p : ℂ → ℂ} {c d : ℂ}
    (hp : HasDerivAt p d c)
    (hfixed : (fun a => quadratic a (p a)) =ᶠ[𝓝 c] p)
    (hsimple : 1 - 2 * p c ≠ 0) (hn : 2 * p c ≠ 0) :
    HasDerivAt (fun a => -Complex.log ((2 * p c)⁻¹ * (2 * p a)))
      (inverseLogResponse (2 * p c)) c := by
  have hone : (2 * p c)⁻¹ * (2 * p c) = 1 := inv_mul_cancel₀ hn
  have hslit : (2 * p c)⁻¹ * (2 * p c) ∈ Complex.slitPlane :=
    hone ▸ Complex.one_mem_slitPlane
  have hnormalized := (hp.const_mul (2 : ℂ)).const_mul ((2 * p c)⁻¹)
  have hlog := ((Complex.hasDerivAt_log hslit).comp c hnormalized).neg
  have hd := fixedPoint_branch_derivative hp hfixed hsimple
  convert hlog using 1
  rw [hone, inv_one, one_mul, hd, inverseLogResponse]
  field_simp [hn, hsimple]

/-- Squared Euclidean gain of complex multiplication. -/
def gainSq (g : ℂ) : ℝ := g.re ^ 2 + g.im ^ 2

theorem gainSq_eq_norm_sq (g : ℂ) : gainSq g = ‖g‖ ^ 2 := by
  rw [Complex.sq_norm]
  change g.re ^ 2 + g.im ^ 2 = g.re * g.re + g.im * g.im
  ring

theorem gainSq_pos {g : ℂ} (hg : g ≠ 0) : 0 < gainSq g := by
  rw [gainSq_eq_norm_sq]
  exact pow_pos (norm_pos_iff.mpr hg) 2

/-- Real Cartesian representation of h ↦ g*h, with rows scale and turn. -/
def responseMatrix (g : ℂ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![g.re, -g.im; g.im, g.re]

/-- Unnormalized positive pure-scale heading (constant-turn tangent). -/
def scaleAxis (g : ℂ) : Fin 2 → ℝ := ![g.re, -g.im]

/-- Unnormalized positive pure-turn heading (constant-scale tangent). -/
def turnAxis (g : ℂ) : Fin 2 → ℝ := ![g.im, g.re]

/-- Individual response-row outer products (rank one when g is nonzero). -/
def scaleSensitivity (g : ℂ) : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.vecMulVec (scaleAxis g) (scaleAxis g)

def turnSensitivity (g : ℂ) : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.vecMulVec (turnAxis g) (turnAxis g)

theorem responseMatrix_mulVec (g h : ℂ) :
    (responseMatrix g).mulVec ![h.re, h.im] = ![(g * h).re, (g * h).im] := by
  funext i
  fin_cases i
  · simp [responseMatrix, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
      Complex.mul_re]
    ring
  · simp [responseMatrix, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
      Complex.mul_im]
    ring

theorem scaleAxis_ne_zero {g : ℂ} (hg : g ≠ 0) : scaleAxis g ≠ 0 := by
  intro h
  apply hg
  apply Complex.ext
  · simpa [scaleAxis] using congrFun h (0 : Fin 2)
  · simpa [scaleAxis] using congrFun h (1 : Fin 2)

theorem turnAxis_ne_zero {g : ℂ} (hg : g ≠ 0) : turnAxis g ≠ 0 := by
  intro h
  apply hg
  apply Complex.ext
  · simpa [turnAxis] using congrFun h (1 : Fin 2)
  · simpa [turnAxis] using congrFun h (0 : Fin 2)

theorem axes_orthogonal (g : ℂ) : dotProduct (scaleAxis g) (turnAxis g) = 0 := by
  simp [scaleAxis, turnAxis, dotProduct, Fin.sum_univ_two]
  ring

theorem scaleAxis_sq_length (g : ℂ) :
    dotProduct (scaleAxis g) (scaleAxis g) = gainSq g := by
  simp [scaleAxis, gainSq, dotProduct, Fin.sum_univ_two]
  ring

theorem turnAxis_sq_length (g : ℂ) :
    dotProduct (turnAxis g) (turnAxis g) = gainSq g := by
  simp [turnAxis, gainSq, dotProduct, Fin.sum_univ_two]
  ring

theorem response_det (g : ℂ) : (responseMatrix g).det = gainSq g := by
  simp [responseMatrix, gainSq, Matrix.det_fin_two]
  ring

theorem response_scaleAxis (g : ℂ) :
    (responseMatrix g).mulVec (scaleAxis g) = ![gainSq g, 0] := by
  funext i
  fin_cases i <;>
    simp [responseMatrix, scaleAxis, gainSq, Matrix.mulVec, dotProduct,
      Fin.sum_univ_two] <;> ring

theorem response_turnAxis (g : ℂ) :
    (responseMatrix g).mulVec (turnAxis g) = ![0, gainSq g] := by
  funext i
  fin_cases i <;>
    simp [responseMatrix, turnAxis, gainSq, Matrix.mulVec, dotProduct,
      Fin.sum_univ_two] <;> ring

/-- For `g ≠ 0`, each rank-one tensor has its own effect direction as a positive
eigendirection, and the other effect direction in its kernel. -/
theorem scaleSensitivity_scaleAxis (g : ℂ) :
    (scaleSensitivity g).mulVec (scaleAxis g) = gainSq g • scaleAxis g := by
  funext i
  fin_cases i <;>
    simp [scaleSensitivity, scaleAxis, gainSq, Matrix.vecMulVec, Matrix.mulVec,
      dotProduct, Fin.sum_univ_two] <;> ring

theorem scaleSensitivity_turnAxis (g : ℂ) :
    (scaleSensitivity g).mulVec (turnAxis g) = 0 := by
  funext i
  fin_cases i <;>
    simp [scaleSensitivity, scaleAxis, turnAxis, Matrix.vecMulVec, Matrix.mulVec,
      dotProduct, Fin.sum_univ_two] <;> ring

theorem turnSensitivity_turnAxis (g : ℂ) :
    (turnSensitivity g).mulVec (turnAxis g) = gainSq g • turnAxis g := by
  funext i
  fin_cases i <;>
    simp [turnSensitivity, turnAxis, gainSq, Matrix.vecMulVec, Matrix.mulVec,
      dotProduct, Fin.sum_univ_two] <;> ring

theorem turnSensitivity_scaleAxis (g : ℂ) :
    (turnSensitivity g).mulVec (scaleAxis g) = 0 := by
  funext i
  fin_cases i <;>
    simp [turnSensitivity, turnAxis, scaleAxis, Matrix.vecMulVec, Matrix.mulVec,
      dotProduct, Fin.sum_univ_two] <;> ring

theorem gram_decomposition (g : ℂ) :
    (responseMatrix g).transpose * responseMatrix g =
      scaleSensitivity g + turnSensitivity g := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [responseMatrix, scaleSensitivity, turnSensitivity, scaleAxis, turnAxis,
      Matrix.vecMulVec, Matrix.mul_apply, Fin.sum_univ_two]

/-- Equal singular gains: AᵀA = |g|² I, including the degenerate g=0 case. -/
theorem response_gram (g : ℂ) :
    (responseMatrix g).transpose * responseMatrix g =
      gainSq g • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [responseMatrix, gainSq, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

/-- Exact Euclidean norm gain in every direction, with no preferred axis. -/
theorem response_norm (g h : ℂ) : ‖g * h‖ = ‖g‖ * ‖h‖ :=
  norm_mul g h

/-- Every pair of Euclidean unit directions has gain ratio one.
For g ≠ 0 this characterizes the Euclidean spectral condition number. -/
theorem unit_direction_gain_ratio {g : ℂ} (hg : g ≠ 0) (h k : ℂ)
    (hh : ‖h‖ = 1) (hk : ‖k‖ = 1) : ‖g * h‖ / ‖g * k‖ = 1 := by
  simp only [norm_mul, hh, hk, mul_one]
  exact div_self (norm_ne_zero_iff.mpr hg)

/-- The unique velocity realizing the two prescribed signed effect rates. -/
theorem response_eq_iff {g : ℂ} (hg : g ≠ 0) (h r : ℂ) :
    g * h = r ↔ h = r / g := by
  rw [eq_div_iff hg, mul_comm h g]

/-- The required Euclidean speed is the requested rate norm divided by gain.
Thus perfect conditioning does not bound the required speed as gain tends to zero. -/
theorem inverse_response_norm (g r : ℂ) : ‖r / g‖ = ‖r‖ / ‖g‖ :=
  norm_div r g

/-- Seam-free positive scale-only unit heading, for a nonzero response. -/
def scaleHeading (g : ℂ) : ℂ := conj g / (‖g‖ : ℂ)

/-- Positive turn-only heading is a Cartesian quarter turn of scale-only. -/
def turnHeading (g : ℂ) : ℂ := Complex.I * scaleHeading g

theorem response_scaleHeading (g : ℂ) :
    g * scaleHeading g = (‖g‖ : ℂ) := by
  rw [scaleHeading, ← mul_div_assoc, Complex.mul_conj']
  field_simp

theorem norm_scaleHeading {g : ℂ} (hg : g ≠ 0) : ‖scaleHeading g‖ = 1 := by
  simp [scaleHeading, norm_ne_zero_iff.mpr hg]

theorem response_turnHeading (g : ℂ) :
    g * turnHeading g = Complex.I * (‖g‖ : ℂ) := by
  rw [turnHeading, mul_left_comm, response_scaleHeading]

theorem norm_turnHeading {g : ℂ} (hg : g ≠ 0) : ‖turnHeading g‖ = 1 := by
  simp [turnHeading, norm_scaleHeading hg]

/-- For a nonzero vector, the real eigenvector equation forces the complex
response itself to be the real eigenvalue. -/
theorem real_eigenvector_iff {g h : ℂ} (hh : h ≠ 0) (μ : ℝ) :
    g * h = (μ : ℂ) * h ↔ g = (μ : ℂ) := by
  exact mul_left_inj' hh

theorem no_real_eigenvector {g h : ℂ} (hg : g.im ≠ 0) (hh : h ≠ 0) (μ : ℝ) :
    g * h ≠ (μ : ℂ) * h := by
  exact fun he => hg (by simpa using congrArg Complex.im ((real_eigenvector_iff hh μ).mp he))

end

end FractalSync.JuliaEffectSpectrum
