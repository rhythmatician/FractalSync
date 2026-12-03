import Mathlib.Logic.Function.Iterate
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
# Finite normalized fields and the shell-offset obstruction

The terminal function includes any inner geometry and its normalization.
The accumulated scale is defined along the actual orbit. These are exact
finite-depth identities, valid for any map and terminal function. Applying
them to a shader requires the same number of executed stages and no altered
floor/bailout path. No field is assumed to be a signed distance function.
-/

namespace FractalSync.PseudoKleinianRecursion

noncomputable section

variable {X : Type*}

/-- Product of the local scales along the first `n` stages. -/
def orbitScale (T : X → X) (scale : X → ℝ) : ℕ → X → ℝ
  | 0, _ => 1
  | n + 1, x => scale x * orbitScale T scale n (T x)

/-- A finite terminal field divided by its accumulated orbit scale. -/
def normalizedField (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (n : ℕ) (x : X) : ℝ :=
  terminal (T^[n] x) / orbitScale T scale n x

/-- Signed shell function; the renderer takes its absolute value. -/
def shellField (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (n : ℕ) (offset : ℝ) (x : X) : ℝ :=
  normalizedField T scale terminal n x - offset

/-- Increasing the budget by one transports the terminal field through one stage. -/
theorem normalizedField_succ (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (n : ℕ) (x : X) :
    normalizedField T scale terminal (n + 1) x =
      normalizedField T scale terminal n (T x) / scale x := by
  simp [normalizedField, orbitScale, Function.iterate_succ_apply, div_div, mul_comm]

/-- A fixed offset is not preserved by recursive normalization. -/
theorem shellField_succ (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (n : ℕ) (offset : ℝ) (x : X) :
    shellField T scale terminal (n + 1) offset x =
      shellField T scale terminal n offset (T x) / scale x -
        offset * (1 - 1 / scale x) := by
  simp only [shellField, normalizedField_succ]
  ring

/-- The recurrence along a verified inverse-branch point. -/
theorem shellField_inverse (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (n : ℕ) (offset : ℝ) {x z : X} (hT : T x = z) :
    shellField T scale terminal (n + 1) offset x =
      shellField T scale terminal n offset z / scale x -
        offset * (1 - 1 / scale x) := by
  simpa only [hT] using shellField_succ T scale terminal n offset x

/-- The exact residual of a transported wall point under a fixed shell offset. -/
theorem inverse_wall_residual (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (n : ℕ) (offset : ℝ) {x z : X} (hT : T x = z)
    (hwall : shellField T scale terminal n offset z = 0) :
    shellField T scale terminal (n + 1) offset x =
      -offset * (1 - 1 / scale x) := by
  simpa only [hwall, zero_div, zero_sub, neg_mul] using
    shellField_inverse T scale terminal n offset hT

/-- A positive fixed offset destroys exact wall transport on an expanding branch. -/
theorem inverse_wall_lt_zero (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (n : ℕ) {offset : ℝ} (hoffset : 0 < offset) {x z : X}
    (hT : T x = z) (hscale : 1 < scale x)
    (hwall : shellField T scale terminal n offset z = 0) :
    shellField T scale terminal (n + 1) offset x < 0 := by
  rw [inverse_wall_residual T scale terminal n offset hT hwall]
  exact mul_neg_of_neg_of_pos (neg_lt_zero.mpr hoffset)
    (sub_pos.mpr ((div_lt_one (lt_trans zero_lt_one hscale)).mpr hscale))

/-- Without a terminal offset, the zero set transports exactly across depths. -/
theorem zero_offset_inverse_iff (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (n : ℕ) {x z : X} (hT : T x = z) (hscale : scale x ≠ 0) :
    shellField T scale terminal (n + 1) 0 x = 0 ↔
      shellField T scale terminal n 0 z = 0 := by
  simp [shellField_inverse T scale terminal n 0 hT, hscale]

/-- The finite recurrence over any number of additional stages. -/
theorem normalizedField_add (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (m n : ℕ) (x : X) :
    normalizedField T scale terminal (m + n) x =
      normalizedField T scale terminal n (T^[m] x) / orbitScale T scale m x := by
  induction m generalizing x with
  | zero => simp [orbitScale]
  | succ m ih =>
      rw [Nat.succ_add, normalizedField_succ, ih]
      simp [Function.iterate_succ_apply, orbitScale, div_div, mul_comm]

/-- The exact fixed-offset residual over an arbitrary number of extra stages. -/
theorem shellField_add (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (m n : ℕ) (offset : ℝ) (x : X) :
    shellField T scale terminal (m + n) offset x =
      shellField T scale terminal n offset (T^[m] x) / orbitScale T scale m x -
        offset * (1 - 1 / orbitScale T scale m x) := by
  simp only [shellField, normalizedField_add]
  ring

/-- Transporting the offset by the orbit-scale product restores exact covariance.
The target offset depends on the point, so this is not a uniform shell policy. -/
theorem shellField_transported_offset (T : X → X) (scale : X → ℝ)
    (terminal : X → ℝ) (m n : ℕ) (offset : ℝ) (x : X) :
    shellField T scale terminal (m + n) (offset / orbitScale T scale m x) x =
      shellField T scale terminal n offset (T^[m] x) / orbitScale T scale m x := by
  simp only [shellField, normalizedField_add, sub_div]

/-- Pointwise transported offsets send actual source walls to target walls. -/
theorem transported_wall (T : X → X) (scale : X → ℝ) (terminal : X → ℝ)
    (m n : ℕ) (offset : ℝ) {x z : X} (hT : T^[m] x = z)
    (hwall : shellField T scale terminal n offset z = 0) :
    shellField T scale terminal (m + n) (offset / orbitScale T scale m x) x = 0 := by
  simp only [shellField_transported_offset, hT, hwall, zero_div]

end

end FractalSync.PseudoKleinianRecursion
