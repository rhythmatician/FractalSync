import FractalSync.InverseBranchTracking
import FractalSync.InverseOrbitConditioning

/-!
# Causal finite inverse-chain updates

The exact-real specification retains each old inverse level and computes the
new levels in parent-first order. Its root selector is noncomputable; the
theorems do not certify an implementation of complex square root or its
floating-point comparisons. Endpoint guards do not control an unsampled path.
-/

namespace FractalSync.InverseBranchChain

open InverseBranchTracking InverseOrbitConditioning

/-- A deterministic mathematical choice, with arbitrary tie-breaking. -/
noncomputable def nearestRoot (old target : ℂ) : ℂ :=
  Classical.choose (nearest_root_exists old target)

theorem nearestRoot_spec (old target : ℂ) :
    nearestRoot old target ^ 2 = target ∧
      ‖nearestRoot old target - old‖ ≤ ‖nearestRoot old target + old‖ := by
  exact Classical.choose_spec (nearest_root_exists old target)

/-- New parent values are computed before their inverse children. -/
noncomputable def continueChain (c : ℂ) (old : ℕ → ℂ) (anchor : ℂ) : ℕ → ℂ
  | 0 => anchor
  | j + 1 => nearestRoot (old (j + 1)) (continueChain c old anchor j - c)

/-- A scalar envelope uses the root magnitudes at every stored level. -/
noncomputable def errorBudget (old : ℕ → ℂ) (delta initial : ℝ) : ℕ → ℝ
  | 0 => initial
  | j + 1 => (errorBudget old delta initial j + delta) / ‖old (j + 1)‖

/-- The full state update satisfies every inverse equation, including at ties. -/
theorem continueChain_isInverseChain (c : ℂ) (old : ℕ → ℂ) (anchor : ℂ) (n : ℕ) :
    IsInverseChain c (continueChain c old anchor) n := by
  intro j _
  simp only [continueChain, (nearestRoot_spec _ _).1, sub_add_cancel]

/-- Parent displacement and parameter displacement propagate through all stored levels. -/
theorem continueChain_error (c d : ℂ) (old : ℕ → ℂ) (anchor : ℂ)
    (delta initial : ℝ) (n : ℕ) (hchain : IsInverseChain c old n)
    (hnonzero : ∀ j < n, old (j + 1) ≠ 0)
    (hparameter : ‖d - c‖ ≤ delta) (hanchor : ‖anchor - old 0‖ ≤ initial) :
    ‖continueChain d old anchor n - old n‖ ≤ errorBudget old delta initial n := by
  induction n with
  | zero => exact hanchor
  | succ n ih =>
    have hparent := ih (fun j hj => hchain j (hj.trans (Nat.lt_succ_self _)))
      (fun j hj => hnonzero j (hj.trans (Nat.lt_succ_self _)))
    have hchange := parent_square_difference_of_budget (hchain n (Nat.lt_succ_self _))
      (continueChain_isInverseChain d old anchor (n + 1) n (Nat.lt_succ_self _))
      hparent hparameter
    exact (nearest_root_displacement (hnonzero n (Nat.lt_succ_self _))
      (nearestRoot_spec (old (n + 1)) (continueChain d old anchor n - d)).2).trans
      (div_le_div_of_nonneg_right hchange (norm_nonneg _))

/-- A radius budget at every level certifies one entire parent-first update. -/
theorem continueChain_radius (c d : ℂ) (old : ℕ → ℂ) (anchor : ℂ)
    (delta : ℝ) (radius : ℕ → ℝ) (n : ℕ) (hchain : IsInverseChain c old n)
    (hradius : ∀ j < n, 0 ≤ radius (j + 1) ∧ radius (j + 1) < ‖old (j + 1)‖)
    (hstep : ∀ j < n, radius j + delta ≤
      radius (j + 1) * (2 * ‖old (j + 1)‖ - radius (j + 1)))
    (hparameter : ‖d - c‖ ≤ delta) (hanchor : ‖anchor - old 0‖ ≤ radius 0) :
    ‖continueChain d old anchor n - old n‖ ≤ radius n := by
  induction n with
  | zero => exact hanchor
  | succ n ih =>
    have hparent := ih (fun j hj => hchain j (hj.trans (Nat.lt_succ_self _)))
      (fun j hj => hradius j (hj.trans (Nat.lt_succ_self _)))
      (fun j hj => hstep j (hj.trans (Nat.lt_succ_self _)))
    have hchange := parent_square_difference_of_budget (hchain n (Nat.lt_succ_self _))
      (continueChain_isInverseChain d old anchor (n + 1) n (Nat.lt_succ_self _))
      hparent hparameter
    exact nearest_root_radius (nearestRoot_spec _ _).2
      (hradius n (Nat.lt_succ_self _)).1 (hradius n (Nat.lt_succ_self _)).2
      (hchange.trans (hstep n (Nat.lt_succ_self _)))

/-- Each observed input contains the present parameter and present anchor.
The initial chain is supplied explicitly, not reconstructed from its endpoint. -/
noncomputable def trackChain (input : ℕ → ℂ × ℂ) (initial : ℕ → ℂ) : ℕ → ℕ → ℂ
  | 0 => initial
  | t + 1 => continueChain (input t).1 (trackChain input initial t) (input t).2

/-- Future samples cannot affect the state produced by the specified recurrence. -/
theorem trackChain_prefix (input₁ input₂ : ℕ → ℂ × ℂ) (initial : ℕ → ℂ) (n : ℕ)
    (hprefix : ∀ j < n, input₁ j = input₂ j) :
    trackChain input₁ initial n = trackChain input₂ initial n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [trackChain, ih (fun j hj => hprefix j (hj.trans (Nat.lt_succ_self _))),
      hprefix n (Nat.lt_succ_self _)]

end FractalSync.InverseBranchChain
