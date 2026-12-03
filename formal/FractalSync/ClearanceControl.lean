import FractalSync.MovingClearanceBarrier
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Exact local control feasibility for a clearance differential

Issue #283 research only. At a fixed configuration, let `g` represent the
morphology differential in a chosen real inner product. A required clearance
rate correction is the half-space constraint `b ≤ inner g u`. The formulas
below construct its minimum-norm solution and characterize a norm budget.
They do not supply global actuator constraints or an ODE existence theorem.
-/

namespace FractalSync.ClearanceControl

open scoped InnerProductSpace

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- The correction along the gradient. Nonzero-gradient uses are explicit. -/
noncomputable def correction (g : V) (b : ℝ) : V := (max 0 b / ‖g‖ ^ 2) • g

/-- The constructed correction attains exactly the positive required rate. -/
theorem correction_gain (g : V) (b : ℝ) (hg : g ≠ 0) :
    ⟪g, correction g b⟫_ℝ = max 0 b := by
  simp [correction, real_inner_smul_right, real_inner_self_eq_norm_sq,
    pow_ne_zero 2 (norm_ne_zero_iff.mpr hg)]

/-- Exact displacement cost of satisfying the local clearance-rate constraint. -/
theorem correction_norm (g : V) (b : ℝ) (hg : g ≠ 0) :
    ‖correction g b‖ = max 0 b / ‖g‖ := by
  simp only [correction, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (div_nonneg (le_max_left 0 b) (sq_nonneg ‖g‖))]
  field_simp [norm_ne_zero_iff.mpr hg]

/-- Cauchy--Schwarz makes this construction optimal among all corrections that
satisfy the same local clearance-rate inequality. -/
theorem correction_minimal (g : V) (b : ℝ) (hg : g ≠ 0)
    (u : V) (hu : b ≤ ⟪g, u⟫_ℝ) : ‖correction g b‖ ≤ ‖u‖ := by
  rw [correction_norm g b hg, div_le_iff₀ (norm_pos_iff.mpr hg)]
  exact max_le (mul_nonneg (norm_nonneg u) (norm_nonneg g))
    (hu.trans (by simpa only [mul_comm] using real_inner_le_norm g u))

/-- Projecting a proposed morphology velocity onto the admissible half-space
makes the smallest possible change in the chosen inner-product norm. -/
theorem least_change_velocity (g w : V) (target : ℝ) (hg : g ≠ 0) :
    target ≤ ⟪g, w + correction g (target - ⟪g, w⟫_ℝ)⟫_ℝ ∧
      ∀ v : V, target ≤ ⟪g, v⟫_ℝ →
        ‖(w + correction g (target - ⟪g, w⟫_ℝ)) - w‖ ≤ ‖v - w‖ := by
  constructor
  · rw [inner_add_right, correction_gain g _ hg]
    linarith [le_max_right 0 (target - ⟪g, w⟫_ℝ)]
  · intro v hv
    simp only [add_sub_cancel_left]
    apply correction_minimal g _ hg (v - w)
    rw [inner_sub_right]
    linarith

/-- Exact feasibility under a correction-speed budget, including the zero
gradient case. A zero gradient can satisfy only a nonpositive required rate. -/
theorem control_budget_iff (g : V) (b budget : ℝ) (hbudget : 0 ≤ budget) :
    (∃ u : V, ‖u‖ ≤ budget ∧ b ≤ ⟪g, u⟫_ℝ) ↔ b ≤ ‖g‖ * budget := by
  constructor
  · rintro ⟨u, hu, hb⟩
    exact hb.trans ((real_inner_le_norm g u).trans
      (mul_le_mul_of_nonneg_left hu (norm_nonneg g)))
  · intro hb
    by_cases hg : g = 0
    · refine ⟨0, by simpa using hbudget, ?_⟩
      simpa [hg] using hb
    · refine ⟨correction g b, ?_, ?_⟩
      · rw [correction_norm g b hg, div_le_iff₀ (norm_pos_iff.mpr hg)]
        exact max_le (mul_nonneg hbudget (norm_nonneg g))
          (by simpa only [mul_comm] using hb)
      · rw [correction_gain g b hg]
        exact le_max_right 0 b

/-- Applying the local least-change command along an actual differentiable
camera/morphology trajectory preserves clearance. The trajectory, its joint
differential and its nonzero morphology gradient are explicit hypotheses. -/
theorem corrected_joint_clearance
    {World : Type*} [NormedAddCommGroup World] [NormedSpace ℝ World]
    {D : World × V → ℝ} {D' : ℝ → World × V →L[ℝ] ℝ}
    {x vx : ℝ → World} {p w g : ℝ → V} {a b R k t : ℝ}
    (hc : ContinuousOn (fun u => D (x u, p u)) (Set.Icc a b))
    (hD : ∀ u ∈ Set.Ioo a b, HasFDerivAt D (D' u) (x u, p u))
    (hx : ∀ u ∈ Set.Ioo a b, HasDerivAt x (vx u) u)
    (hgradient : ∀ u ∈ Set.Ioo a b, ∀ v : V, D' u (0, v) = ⟪g u, v⟫_ℝ)
    (hg : ∀ u ∈ Set.Ioo a b, g u ≠ 0)
    (hp : ∀ u ∈ Set.Ioo a b, HasDerivAt p
      (w u + correction (g u)
        (-k * (D (x u, p u) - R) - D' u (vx u, 0) - ⟪g u, w u⟫_ℝ)) u)
    (hinitial : R ≤ D (x a, p a)) (ht : t ∈ Set.Icc a b) :
    R ≤ D (x t, p t) := by
  apply FractalSync.MovingClearance.joint_clearance_preserved (k := k) hc hD hx hp _ hinitial ht
  intro u hu
  rw [hgradient u hu]
  have h := (least_change_velocity (g u) (w u)
    (-k * (D (x u, p u) - R) - D' u (vx u, 0)) (hg u hu)).1
  linarith

end FractalSync.ClearanceControl
