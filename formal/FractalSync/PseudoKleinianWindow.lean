import FractalSync.PseudoKleinianShell

/-!
# Finite unions of recursive shell layers

The window is the actual minimum of the unsigned terminal-shell fields at
depths `n` through `n+w`, hence always contains `w+1` fields. Its zero set is
their finite union. Positive recursive scaling commutes with this minimum.

These exact-real identities shift the entire depth window. They do not assert
fixed-depth self-similarity or a distance bound. A renderer application must
execute every required stage through `n+w` (and the shifted upper depth),
without a count cap, early bailout, or altered recurrence changing those fields.
-/

namespace FractalSync.PseudoKleinianWindow

open FractalSync.PseudoKleinianRecursion FractalSync.PseudoKleinianShell

noncomputable section

variable {X : Type*}

/-- Nonempty recursive minimum of the unsigned shells at depths `n,...,n+w`. -/
def windowField (T : X → X) (scale terminal seed : X → ℝ) (n : ℕ) : ℕ → X → ℝ
  | 0, x => |terminalShell T scale terminal seed n x|
  | w + 1, x => min (windowField T scale terminal seed n w x)
      |terminalShell T scale terminal seed (n + (w + 1)) x|

/-- The window is an unsigned field, even when individual signed shells differ. -/
theorem windowField_nonneg (T : X → X) (scale terminal seed : X → ℝ)
    (n w : ℕ) (x : X) : 0 ≤ windowField T scale terminal seed n w x := by
  induction w with
  | zero => exact abs_nonneg _
  | succ w ih => exact le_min ih (abs_nonneg _)

/-- The window's zero set is exactly the finite union of its component zero sets. -/
theorem windowField_eq_zero_iff (T : X → X) (scale terminal seed : X → ℝ)
    (n w : ℕ) (x : X) :
    windowField T scale terminal seed n w x = 0 ↔
      ∃ i ≤ w, terminalShell T scale terminal seed (n + i) x = 0 := by
  induction w with
  | zero => simp [windowField]
  | succ w ih =>
      simp only [windowField, min_eq_iff, Nat.le_succ_iff, or_and_right, exists_or,
        ← ih, exists_eq_left, Nat.succ_eq_add_one, abs_eq_zero]
      exact or_congr
        (and_iff_left_of_imp fun h => by
          simpa only [h] using (abs_nonneg (terminalShell T scale terminal seed (n + (w + 1)) x)))
        (and_iff_left_of_imp fun h => by
          simpa only [h, abs_zero] using (windowField_nonneg T scale terminal seed n w x))

/-- Shifting every depth by one preserves the recursive scale factor. -/
theorem windowField_succ (T : X → X) (scale terminal seed : X → ℝ)
    (n w : ℕ) (x : X) (hscale : 0 < scale x) :
    windowField T scale terminal seed (n + 1) w x =
      windowField T scale terminal seed n w (T x) / scale x := by
  induction w generalizing n with
  | zero => simp only [windowField, terminalShell_succ, abs_div, abs_of_pos hscale]
  | succ w ih =>
      simp only [windowField, ih, Nat.add_right_comm n 1 (w + 1), terminalShell_succ,
        abs_div, abs_of_pos hscale, min_div_div_right hscale.le]

/-- Any finite depth shift transports the entire window by the same orbit scale. -/
theorem windowField_add (T : X → X) (scale terminal seed : X → ℝ)
    (m n w : ℕ) (x : X) (hscale : ∀ i < m, 0 < scale (T^[i] x)) :
    windowField T scale terminal seed (m + n) w x =
      windowField T scale terminal seed n w (T^[m] x) / orbitScale T scale m x := by
  induction m generalizing x with
  | zero => simp [orbitScale]
  | succ m ih =>
      rw [Nat.succ_add, windowField_succ T scale terminal seed (m + n) w x
        (hscale 0 (Nat.zero_lt_succ m)), ih (T x) (fun i hi => by
          simpa only [Function.iterate_succ_apply] using hscale (i + 1) (Nat.succ_lt_succ hi))]
      simp only [Function.iterate_succ_apply, orbitScale, div_div, mul_comm]

end

end FractalSync.PseudoKleinianWindow
