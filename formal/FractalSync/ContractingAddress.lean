import Mathlib.Topology.ContinuousMap.Bounded.Basic
import Mathlib.Topology.MetricSpace.Contracting

/-!
# Infinite addresses for uniformly contracting branches

A branch system on a nonempty complete bounded metric space constructs an
entire coherent address orbit by the contraction theorem on bounded sequences.
The same construction gives a uniform perturbation estimate. No convergent
address sequence or exhaustive symbolic coding is assumed by these results.
-/

namespace FractalSync.ContractingAddress

open Filter
open scoped NNReal BoundedContinuousFunction Topology

variable {A X : Type*} [MetricSpace X]

/-- Quantitative data for self-maps of a bounded metric space. -/
structure System (A X : Type*) [MetricSpace X] where
  branch : A → X → X
  q : ℝ≥0
  q_lt_one : q < 1
  lipschitz : ∀ a, LipschitzWith q (branch a)
  diameter : ℝ
  diameter_bound : ∀ x y : X, dist x y ≤ diameter
  seed : X

namespace System

variable (S : System A X)

/-- Pull one inverse branch back at every position of a bounded sequence. -/
def pullback (ω : ℕ → A) (u : ℕ →ᵇ X) : ℕ →ᵇ X :=
  BoundedContinuousFunction.mkOfDiscrete
    (fun n => S.branch (ω n) (u (n + 1))) S.diameter
    (fun _ _ => S.diameter_bound _ _)

@[simp] theorem pullback_apply (ω : ℕ → A) (u : ℕ →ᵇ X) (n : ℕ) :
    S.pullback ω u n = S.branch (ω n) (u (n + 1)) := rfl

theorem pullback_contracting (ω : ℕ → A) :
    ContractingWith S.q (S.pullback ω) := by
  refine ⟨S.q_lt_one, LipschitzWith.of_dist_le_mul fun u v => ?_⟩
  apply BoundedContinuousFunction.dist_le_iff_of_nonempty.mpr
  exact fun n => ((S.lipschitz (ω n)).dist_le_mul _ _).trans
    (mul_le_mul_of_nonneg_left (BoundedContinuousFunction.dist_coe_le_dist (n + 1))
      S.q.coe_nonneg)

/-- A finite pullback of a constant terminal point, starting at address index `n`. -/
def finitePullback (ω : ℕ → A) (x : X) (N n : ℕ) : X :=
  ((S.pullback ω)^[N] (BoundedContinuousFunction.const ℕ x)) n

@[simp] theorem finitePullback_zero (ω : ℕ → A) (x : X) (n : ℕ) :
    S.finitePullback ω x 0 n = x := rfl

theorem finitePullback_succ (ω : ℕ → A) (x : X) (N n : ℕ) :
    S.finitePullback ω x (N + 1) n =
      S.branch (ω n) (S.finitePullback ω x N (n + 1)) := by
  simp only [finitePullback, Function.iterate_succ_apply', pullback_apply]

variable [CompleteSpace X]

/-- The unique coherent bounded sequence for an infinite address. -/
noncomputable def orbit (ω : ℕ → A) : ℕ →ᵇ X :=
  letI : Nonempty (ℕ →ᵇ X) := ⟨BoundedContinuousFunction.const ℕ S.seed⟩
  (S.pullback_contracting ω).fixedPoint (S.pullback ω)

theorem orbit_fixed (ω : ℕ → A) :
    Function.IsFixedPt (S.pullback ω) (S.orbit ω) := by
  letI : Nonempty (ℕ →ᵇ X) := ⟨BoundedContinuousFunction.const ℕ S.seed⟩
  exact (S.pullback_contracting ω).fixedPoint_isFixedPt

theorem orbit_coherent (ω : ℕ → A) (n : ℕ) :
    S.branch (ω n) (S.orbit ω (n + 1)) = S.orbit ω n :=
  congrArg (fun u : ℕ →ᵇ X => u n) (S.orbit_fixed ω)

theorem orbit_eq_of_coherent (ω : ℕ → A) (x : ℕ → X)
    (hx : ∀ n, S.branch (ω n) (x (n + 1)) = x n) (n : ℕ) :
    S.orbit ω n = x n := by
  let u : ℕ →ᵇ X := BoundedContinuousFunction.mkOfDiscrete x S.diameter
    (fun _ _ => S.diameter_bound _ _)
  have hu : Function.IsFixedPt (S.pullback ω) u :=
    BoundedContinuousFunction.ext hx
  exact congrArg (fun v : ℕ →ᵇ X => v n)
    ((S.pullback_contracting ω).fixedPoint_unique' (S.orbit_fixed ω) hu)

/-- Dropping address symbols selects the corresponding tail of the same orbit. -/
theorem orbit_shift (ω : ℕ → A) (k n : ℕ) :
    S.orbit (fun j => ω (j + k)) n = S.orbit ω (n + k) := by
  apply S.orbit_eq_of_coherent
  simpa only [Nat.add_right_comm _ 1] using (fun j => S.orbit_coherent ω (j + k))

/-- A uniform perturbation of the branches controls every point of the
constructed infinite address orbit, with the geometric gain `1/(1-q)`. -/
theorem orbit_dist_le (T : System A X) (ω : ℕ → A) {C : ℝ}
    (hclose : ∀ a x, dist (S.branch a x) (T.branch a x) ≤ C) (n : ℕ) :
    dist (S.orbit ω n) (T.orbit ω n) ≤ C / (1 - S.q) := by
  apply le_trans (BoundedContinuousFunction.dist_coe_le_dist n)
  apply (S.pullback_contracting ω).dist_fixedPoint_fixedPoint_of_dist_le'
    (T.pullback ω) (S.orbit_fixed ω) (T.orbit_fixed ω)
  exact fun u => BoundedContinuousFunction.dist_le_iff_of_nonempty.mpr
    (fun k => hclose (ω k) (u (k + 1)))

/-- The finite pullbacks converge at a uniform geometric rate, independent of
the chosen terminal point. -/
theorem finitePullback_error (ω : ℕ → A) (x : X) (N n : ℕ) :
    dist (S.finitePullback ω x N n) (S.orbit ω n) ≤ (S.q : ℝ) ^ N * S.diameter := by
  have h := ((S.pullback_contracting ω).toLipschitzWith.iterate N).dist_le_mul
    (BoundedContinuousFunction.const ℕ x) (S.orbit ω)
  rw [((S.orbit_fixed ω).iterate N).eq, NNReal.coe_pow] at h
  exact (BoundedContinuousFunction.dist_coe_le_dist n).trans (h.trans
    (mul_le_mul_of_nonneg_left
      (BoundedContinuousFunction.dist_le_iff_of_nonempty.mpr
        (fun k => S.diameter_bound x (S.orbit ω k)))
      (pow_nonneg S.q.coe_nonneg N)))

theorem finitePullback_tendsto (ω : ℕ → A) (x : X) (n : ℕ) :
    Tendsto (fun N => S.finitePullback ω x N n) atTop (𝓝 (S.orbit ω n)) := by
  letI : Nonempty (ℕ →ᵇ X) := ⟨BoundedContinuousFunction.const ℕ S.seed⟩
  exact ((BoundedContinuousFunction.lipschitz_evalx n).continuous.tendsto _).comp
    ((S.pullback_contracting ω).tendsto_iterate_fixedPoint
      (BoundedContinuousFunction.const ℕ x))

end System
end FractalSync.ContractingAddress
