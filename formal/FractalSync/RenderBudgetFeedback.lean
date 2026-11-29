import FractalSync.TrajectoryError
import Mathlib.Topology.MetricSpace.Lipschitz

/-!
# Quantitative consequences of rendering feedback

Research for issue #283. `RenderBudgetIndependence` excludes presentation data
from authoritative ticks. This file quantifies a weaker architecture in which
budget-dependent measurements are allowed to affect policy and Physics.

The results are conditional stability estimates for exact metric-space maps.
They supply no Lipschitz constants for a trained policy or real renderer, and
no Rust/floating-point or wall-clock guarantee.
-/

open scoped BigOperators NNReal

namespace FractalSync.RenderBudgetFeedback

variable {State Input Budget Observation Action : Type*}

/-- Canonical ticks evaluated using a possibly different rendering budget at
each tick. Arbitrary adaptive schedules are covered after fixing their realized
budget sequences. -/
def trajectory (step : Input → Budget → State → State)
    (inputs : ℕ → Input) (budgets : ℕ → Budget) (initial : State) : ℕ → State
  | 0 => initial
  | n + 1 => step (inputs n) (budgets n) (trajectory step inputs budgets initial n)

variable [MetricSpace State]

/-- A state gain and a same-state budget defect compose into one actual-step
error estimate. Only the first budget's state dependence needs the gain bound. -/
theorem step_budget_error (step : Input → Budget → State → State)
    (input : Input) (first second : Budget) (x y : State) (gain defect : ℝ)
    (hstate : dist (step input first x) (step input first y) ≤ gain * dist x y)
    (hbudget : dist (step input first y) (step input second y) ≤ defect) :
    dist (step input first x) (step input second y) ≤ gain * dist x y + defect := by
  exact (dist_triangle _ (step input first y) _).trans (add_le_add hstate hbudget)

/-- A one-tick comparison accumulates along the actual recursively defined
trajectories. -/
theorem trajectory_step_envelope (step : Input → Budget → State → State)
    (inputs : ℕ → Input) (first second : ℕ → Budget) (x y : State)
    (gain defect : ℝ) (hgain : 0 ≤ gain)
    (hstep : ∀ n a b, dist (step (inputs n) (first n) a)
      (step (inputs n) (second n) b) ≤ gain * dist a b + defect) (n : ℕ) :
    dist (trajectory step inputs first x n) (trajectory step inputs second y n) ≤
      FractalSync.ScaleMetric.trajectoryEnvelope gain defect (dist x y) n := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
    exact (hstep n (trajectory step inputs first x n)
      (trajectory step inputs second y n)).trans
        (add_le_add_right (mul_le_mul_of_nonneg_left ih hgain) defect)

/-- Actual trajectories under two rendering budgets obey the accumulated
feedback envelope. The comparison uses the same ordered canonical inputs. -/
theorem trajectory_budget_envelope (step : Input → Budget → State → State)
    (inputs : ℕ → Input) (first second : ℕ → Budget) (x y : State)
    (gain defect : ℝ) (hgain : 0 ≤ gain)
    (hstate : ∀ n a b, dist (step (inputs n) (first n) a)
      (step (inputs n) (first n) b) ≤ gain * dist a b)
    (hbudget : ∀ n b, dist (step (inputs n) (first n) b)
      (step (inputs n) (second n) b) ≤ defect) (n : ℕ) :
    dist (trajectory step inputs first x n) (trajectory step inputs second y n) ≤
      FractalSync.ScaleMetric.trajectoryEnvelope gain defect (dist x y) n := by
  exact trajectory_step_envelope step inputs first second x y gain defect hgain
    (fun n a b => step_budget_error step (inputs n) (first n) (second n) a b
      gain defect (hstate n a b) (hbudget n b)) n

/-- Explicit finite-horizon amplification, valid also at gain one without a
division by zero. The sum is linear in the horizon when `gain = 1`. -/
theorem trajectory_budget_bound (step : Input → Budget → State → State)
    (inputs : ℕ → Input) (first second : ℕ → Budget) (x y : State)
    (gain defect : ℝ) (hgain : 0 ≤ gain)
    (hstate : ∀ n a b, dist (step (inputs n) (first n) a)
      (step (inputs n) (first n) b) ≤ gain * dist a b)
    (hbudget : ∀ n b, dist (step (inputs n) (first n) b)
      (step (inputs n) (second n) b) ≤ defect) (n : ℕ) :
    dist (trajectory step inputs first x n) (trajectory step inputs second y n) ≤
      gain ^ n * dist x y + defect * ∑ j ∈ Finset.range n, gain ^ j := by
  simpa only [FractalSync.ScaleMetric.trajectoryEnvelope_eq] using
    trajectory_budget_envelope step inputs first second x y gain defect hgain hstate hbudget n

/-- A closed-loop update whose observation can depend on rendering budget. -/
def closedLoopStep (observe : Input → Budget → State → Observation)
    (policy : Observation → Action) (advance : Input → State → Action → State)
    (input : Input) (budget : Budget) (state : State) : State :=
  advance input state (policy (observe input budget state))

/-- Observation error is amplified by policy and action-to-state sensitivity.
The result derives the feedback coefficient from the actual composition,
rather than postulating an already accumulated trajectory error. -/
theorem closedLoopStep_error [MetricSpace Observation] [MetricSpace Action]
    (observe : Input → Budget → State → Observation)
    (policy : Observation → Action) (advance : Input → State → Action → State)
    (input : Input) (first second : Budget) (x y : State)
    (stateGain actionGain observationGain observationError : ℝ) (policyGain : ℝ≥0)
    (haction : 0 ≤ actionGain) (hpolicy : LipschitzWith policyGain policy)
    (hobserve : dist (observe input first x) (observe input second y) ≤
      observationGain * dist x y + observationError)
    (hadvance : dist (advance input x (policy (observe input first x)))
      (advance input y (policy (observe input second y))) ≤
        stateGain * dist x y + actionGain *
          dist (policy (observe input first x)) (policy (observe input second y))) :
    dist (closedLoopStep observe policy advance input first x)
      (closedLoopStep observe policy advance input second y) ≤
      (stateGain + actionGain * policyGain * observationGain) * dist x y +
        actionGain * policyGain * observationError := by
  have hcontrol := hpolicy.dist_le_mul_of_le hobserve
  have hbound := hadvance.trans
    (add_le_add_left (mul_le_mul_of_nonneg_left hcontrol haction) _)
  convert hbound using 1
  ring

/-- Compositional observation/policy/Physics bounds imply a whole-trajectory
budget sensitivity bound. No contractivity is presumed: gain can exceed one. -/
theorem closedLoop_trajectory_bound [MetricSpace Observation] [MetricSpace Action]
    (observe : Input → Budget → State → Observation)
    (policy : Observation → Action) (advance : Input → State → Action → State)
    (inputs : ℕ → Input) (first second : ℕ → Budget) (x y : State)
    (stateGain actionGain observationGain observationError : ℝ) (policyGain : ℝ≥0)
    (hstate : 0 ≤ stateGain) (haction : 0 ≤ actionGain)
    (hobservation : 0 ≤ observationGain) (hpolicy : LipschitzWith policyGain policy)
    (hobserve : ∀ n a b, dist (observe (inputs n) (first n) a)
      (observe (inputs n) (second n) b) ≤ observationGain * dist a b + observationError)
    (hadvance : ∀ input a b u v, dist (advance input a u) (advance input b v) ≤
      stateGain * dist a b + actionGain * dist u v) (n : ℕ) :
    let gain := stateGain + actionGain * policyGain * observationGain
    let defect := actionGain * policyGain * observationError
    dist (trajectory (closedLoopStep observe policy advance) inputs first x n)
      (trajectory (closedLoopStep observe policy advance) inputs second y n) ≤
        gain ^ n * dist x y + defect * ∑ j ∈ Finset.range n, gain ^ j := by
  have hg : 0 ≤ stateGain + actionGain * policyGain * observationGain :=
    add_nonneg hstate (mul_nonneg (mul_nonneg haction policyGain.coe_nonneg) hobservation)
  have hb := trajectory_step_envelope (closedLoopStep observe policy advance)
    inputs first second x y (stateGain + actionGain * policyGain * observationGain)
    (actionGain * policyGain * observationError) hg
    (fun k a b => closedLoopStep_error observe policy advance (inputs k) (first k)
      (second k) a b stateGain actionGain observationGain observationError policyGain
      haction hpolicy (hobserve k a b) (hadvance (inputs k) a b _ _)) n
  simpa only [FractalSync.ScaleMetric.trajectoryEnvelope_eq] using hb

/-- Even nonexpansive authoritative dynamics can accumulate a persistent
budget defect linearly in canonical tick count. -/
theorem trajectory_budget_nonexpansive (step : Input → Budget → State → State)
    (inputs : ℕ → Input) (first second : ℕ → Budget) (x y : State) (defect : ℝ)
    (hstate : ∀ n a b, dist (step (inputs n) (first n) a)
      (step (inputs n) (first n) b) ≤ dist a b)
    (hbudget : ∀ n b, dist (step (inputs n) (first n) b)
      (step (inputs n) (second n) b) ≤ defect) (n : ℕ) :
    dist (trajectory step inputs first x n) (trajectory step inputs second y n) ≤
      dist x y + (n : ℝ) * defect := by
  simpa [mul_comm] using trajectory_budget_bound step inputs first second x y
    1 defect zero_le_one (by simpa using hstate) hbudget n

/-- Strict contraction gives a sufficient horizon-independent defect bound
for executions with a common initial state. -/
theorem trajectory_contractive_budget (step : Input → Budget → State → State)
    (inputs : ℕ → Input) (first second : ℕ → Budget) (initial : State)
    (gain defect : ℝ) (hgain : 0 ≤ gain) (hcontract : gain < 1) (hdefect : 0 ≤ defect)
    (hstep : ∀ n a b, dist (step (inputs n) (first n) a)
      (step (inputs n) (second n) b) ≤ gain * dist a b + defect) (n : ℕ) :
    dist (trajectory step inputs first initial n) (trajectory step inputs second initial n) ≤
      defect / (1 - gain) := by
  induction n with
  | zero => simpa only [trajectory, dist_self] using
      div_nonneg hdefect (sub_pos.mpr hcontract).le
  | succ n ih =>
    have hnext := (hstep n (trajectory step inputs first initial n)
      (trajectory step inputs second initial n)).trans
        (add_le_add_right (mul_le_mul_of_nonneg_left ih hgain) defect)
    convert hnext using 1
    field_simp [ne_of_gt (sub_pos.mpr hcontract)]
    ring

/-- Exact elementary counterexample: a persistent budget-dependent additive
measurement changes every authoritative tick by `bias`. -/
theorem trajectory_constant_bias (initial bias : ℝ) (n : ℕ) :
    trajectory (fun (_ : Unit) (budget : ℝ) state => state + budget)
      (fun _ => ()) (fun _ => bias) initial n = initial + (n : ℝ) * bias := by
  induction n with
  | zero => simp [trajectory]
  | succ n ih =>
    simp only [trajectory, ih, Nat.cast_add, Nat.cast_one]
    ring

/-- The linear defect estimate is attained exactly, even with nonexpansive
state dependence and arbitrarily small persistent budget bias. -/
theorem constant_bias_distance (initial bias : ℝ) (n : ℕ) :
    dist (trajectory (fun (_ : Unit) (budget : ℝ) state => state + budget)
      (fun _ => ()) (fun _ => (0 : ℝ)) initial n)
      (trajectory (fun (_ : Unit) (budget : ℝ) state => state + budget)
        (fun _ => ()) (fun _ => bias) initial n) = (n : ℝ) * |bias| := by
  simp [trajectory_constant_bias]

/-- No uniform all-horizon trajectory tolerance follows merely from a small
nonzero per-tick rendering bias: this explicit system eventually exceeds
every proposed finite tolerance. -/
theorem constant_bias_unbounded (initial bias tolerance : ℝ) (hbias : bias ≠ 0) :
    ∃ n : ℕ, tolerance <
      dist (trajectory (fun (_ : Unit) (budget : ℝ) state => state + budget)
        (fun _ => ()) (fun _ => (0 : ℝ)) initial n)
        (trajectory (fun (_ : Unit) (budget : ℝ) state => state + budget)
          (fun _ => ()) (fun _ => bias) initial n) := by
  obtain ⟨n, hn⟩ := exists_nat_gt (tolerance / |bias|)
  refine ⟨n, ?_⟩
  simpa only [constant_bias_distance] using (div_lt_iff₀ (abs_pos.mpr hbias)).mp hn

end FractalSync.RenderBudgetFeedback
