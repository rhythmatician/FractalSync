import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Separating local Julia effects in an orthonormal frame

A row gives the first-order response of one measured observable. The speed
is measured in the supplied orthonormal frame, with no renderer assumptions.
-/

namespace FractalSync.JuliaEffectDirections

/-- First-order response of a row to an intrinsic coordinate velocity. -/
def response (row v : ℝ × ℝ) : ℝ :=
  row.1 * v.1 + row.2 * v.2

/-- Squared intrinsic speed in an orthonormal frame. -/
def sqNorm (v : ℝ × ℝ) : ℝ :=
  v.1 ^ 2 + v.2 ^ 2

/-- Signed determinant of the two response rows. -/
def det (a b : ℝ × ℝ) : ℝ :=
  a.1 * b.2 - a.2 * b.1

/-- Exact tradeoff when the second observable is held fixed. -/
theorem constrained_response_sq (a b v : ℝ × ℝ) (hold : response b v = 0) :
    response a v ^ 2 * sqNorm b = det a b ^ 2 * sqNorm v := by
  calc
    response a v ^ 2 * sqNorm b =
        (b.2 * response a v - a.2 * response b v) ^ 2 +
        (a.1 * response b v - b.1 * response a v) ^ 2 := by
          rw [hold]
          unfold sqNorm
          ring
    _ = det a b ^ 2 * sqNorm v := by
      unfold det response sqNorm
      ring

/-- The unique velocity for an arbitrary response pair when the rows have full rank. -/
theorem existsUnique_response (a b : ℝ × ℝ) (x y : ℝ) (h : det a b ≠ 0) :
    ∃! v : ℝ × ℝ, response a v = x ∧ response b v = y := by
  refine ⟨((b.2 * x - a.2 * y) / det a b, (a.1 * y - b.1 * x) / det a b), ?_, ?_⟩
  · constructor <;> simp only [response] <;> field_simp [h] <;> unfold det <;> ring
  · intro v hv
    apply Prod.ext <;> apply (eq_div_iff h).2 <;> rw [← hv.1, ← hv.2] <;>
      unfold det response <;> ring

/-- Both isolated unit effects are achievable exactly when the rows have full rank. -/
theorem has_both_pure_responses_iff (a b : ℝ × ℝ) :
    (∃ u v : ℝ × ℝ, response a u = 1 ∧ response b u = 0 ∧
      response a v = 0 ∧ response b v = 1) ↔ det a b ≠ 0 := by
  constructor
  · rintro ⟨u, v, hau, hbu, hav, hbv⟩ h
    have hdet : response a u * response b v - response b u * response a v =
        det a b * det u v := by
      unfold response det
      ring
    simp [hau, hbu, hav, hbv, h] at hdet
  · intro h
    obtain ⟨u, hu, _⟩ := existsUnique_response a b 1 0 h
    obtain ⟨v, hv, _⟩ := existsUnique_response a b 0 1 h
    exact ⟨u, v, hu.1, hu.2, hv.1, hv.2⟩

/-- Squared intrinsic speed needed for a unit response with the other row held fixed. -/
theorem unit_pure_response_cost_sq (a b v : ℝ × ℝ) (h : det a b ≠ 0)
    (target : response a v = 1) (hold : response b v = 0) :
    sqNorm v = sqNorm b / det a b ^ 2 := by
  apply (eq_div_iff (pow_ne_zero 2 h)).2
  simpa [target, mul_comm] using (constrained_response_sq a b v hold).symm

/-- A perpendicular direction holds the second observable fixed and witnesses the rate. -/
theorem perpendicular_response (a b : ℝ × ℝ) :
    let v : ℝ × ℝ := (b.2, -b.1)
    response a v = det a b ∧ response b v = 0 ∧ sqNorm v = sqNorm b := by
  dsimp [response, det, sqNorm]
  exact ⟨by ring, by ring, by ring⟩

/-- Without a held constraint, the row norm controls the rate. -/
theorem response_sq_le (a v : ℝ × ℝ) :
    response a v ^ 2 ≤ sqNorm a * sqNorm v := by
  have h : response a v ^ 2 + det a v ^ 2 = sqNorm a * sqNorm v := by
    unfold response det sqNorm
    ring
  linarith [sq_nonneg (det a v)]

/-- The unconstrained bound is attained along the row itself. -/
theorem response_along_row (a : ℝ × ℝ) :
    response a a = sqNorm a := by
  unfold response sqNorm
  ring

end FractalSync.JuliaEffectDirections
