import FractalSync.PseudoKleinianRecursion

/-!
# A coherent terminal-offset policy

Both the terminal geometry and its offset are evaluated at the end of the
finite orbit and divided by the same accumulated scale. The resulting shell
has exact covariance between different outer depths. This is a depth-dependent
field construction, not a fixed-depth self-similarity or a distance estimate.
-/

namespace FractalSync.PseudoKleinianShell

open FractalSync.PseudoKleinianRecursion

noncomputable section

variable {X : Type*}

/-- An offset seed transported through the finite orbit, with the same scale
normalization as the terminal geometry. -/
def terminalOffset (T : X → X) (scale seed : X → ℝ) (n : ℕ) (x : X) : ℝ :=
  seed (T^[n] x) / orbitScale T scale n x

/-- A finite shell with its offset evaluated in terminal coordinates. -/
def terminalShell (T : X → X) (scale terminal seed : X → ℝ)
    (n : ℕ) (x : X) : ℝ :=
  (terminal (T^[n] x) - seed (T^[n] x)) / orbitScale T scale n x

/-- The canonical terminal offset is exactly the unique depth sequence with
the specified seed and one-stage covariance. Division is totalized, so this
algebraic characterization does not require positivity of the scales. -/
theorem offset_sequence_iff (T : X → X) (scale seed : X → ℝ)
    (d : ℕ → X → ℝ) :
    d = terminalOffset T scale seed ↔
      (∀ x, d 0 x = seed x) ∧
      ∀ n x, d (n + 1) x = d n (T x) / scale x := by
  constructor
  case mpr =>
    rintro ⟨hzero, hstep⟩
    funext n x
    induction n generalizing x with
    | zero => simpa [terminalOffset, orbitScale] using hzero x
    | succ n ih =>
        simpa only [hstep, ih] using (normalizedField_succ T scale seed n x).symm
  case mp =>
    rintro rfl
    exact ⟨fun x => by simp [terminalOffset, orbitScale],
      fun n x => normalizedField_succ T scale seed n x⟩

/-- The policy is the existing normalized terminal field with a canonical
point- and depth-dependent outer offset. -/
theorem terminalShell_eq_shellField (T : X → X) (scale terminal seed : X → ℝ)
    (n : ℕ) (x : X) :
    terminalShell T scale terminal seed n x =
      shellField T scale terminal n (terminalOffset T scale seed n x) x := by
  simp only [terminalShell, shellField, normalizedField, terminalOffset, sub_div]

/-- Geometry and offset acquire the same one-stage factor. -/
theorem terminalShell_succ (T : X → X) (scale terminal seed : X → ℝ)
    (n : ℕ) (x : X) :
    terminalShell T scale terminal seed (n + 1) x =
      terminalShell T scale terminal seed n (T x) / scale x := by
  exact normalizedField_succ T scale (fun y => terminal y - seed y) n x

/-- Exact covariance through any finite number of additional stages. -/
theorem terminalShell_add (T : X → X) (scale terminal seed : X → ℝ)
    (m n : ℕ) (x : X) :
    terminalShell T scale terminal seed (m + n) x =
      terminalShell T scale terminal seed n (T^[m] x) / orbitScale T scale m x := by
  exact normalizedField_add T scale (fun y => terminal y - seed y) m n x

/-- Only the executed orbit stages need positive scales. -/
theorem orbitScale_pos (T : X → X) (scale : X → ℝ) (m : ℕ) (x : X)
    (hscale : ∀ i < m, 0 < scale (T^[i] x)) :
    0 < orbitScale T scale m x := by
  induction m generalizing x with
  | zero => exact zero_lt_one
  | succ m ih =>
      exact mul_pos (hscale 0 (Nat.zero_lt_succ m))
        (ih (T x) (fun i hi => by
          simpa only [Function.iterate_succ_apply] using hscale (i + 1) (Nat.succ_lt_succ hi)))

/-- A positive executed scale product transports walls and both signed sides
exactly. The comparison is between depths `n` and `m+n`. -/
theorem terminalShell_sign_transport (T : X → X) (scale terminal seed : X → ℝ)
    (m n : ℕ) (x : X) (hscale : ∀ i < m, 0 < scale (T^[i] x)) :
    (terminalShell T scale terminal seed (m + n) x = 0 ↔
      terminalShell T scale terminal seed n (T^[m] x) = 0) ∧
    (terminalShell T scale terminal seed (m + n) x < 0 ↔
      terminalShell T scale terminal seed n (T^[m] x) < 0) ∧
    (0 < terminalShell T scale terminal seed (m + n) x ↔
      0 < terminalShell T scale terminal seed n (T^[m] x)) := by
  have hproduct := orbitScale_pos T scale m x hscale
  simp only [terminalShell_add, div_eq_zero_iff, hproduct.ne', or_false,
    div_lt_iff₀ hproduct, zero_mul, div_pos_iff_of_pos_right hproduct, and_self]

/-- At a fixed point the terminal-offset policy changes with depth by exactly
the reciprocal power of the local scale. -/
theorem terminalOffset_at_fixed (T : X → X) (scale seed : X → ℝ)
    (n : ℕ) {x : X} (hfixed : T x = x) :
    terminalOffset T scale seed n x = seed x / (scale x) ^ n := by
  induction n with
  | zero => simp [terminalOffset, orbitScale]
  | succ n ih =>
      simpa only [hfixed, ih, div_div, pow_succ] using
        ((offset_sequence_iff T scale seed (terminalOffset T scale seed)).mp rfl).2 n x

/-- A depth-independent offset satisfying recursive covariance must vanish at
an expanding fixed point. In particular it cannot remain strictly positive
there, even if it varies with position elsewhere. -/
theorem stationary_offset_zero_at_fixed (T : X → X) (scale offset : X → ℝ)
    {x : X} (hfixed : T x = x) (hscale : 1 < scale x)
    (hcovariant : offset x = offset (T x) / scale x) : offset x = 0 := by
  have hmul : offset x * scale x = offset x :=
    (eq_div_iff (lt_trans zero_lt_one hscale).ne').mp
      (by simpa only [hfixed] using hcovariant)
  have hproduct : offset x * (scale x - 1) = 0 := by
    rw [mul_sub, mul_one, hmul, sub_self]
  exact (mul_eq_zero.mp hproduct).resolve_right (sub_ne_zero.mpr hscale.ne')

end

end FractalSync.PseudoKleinianShell
