import FractalSync.RecursiveContraction
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Hysteresis prevents rapid reversals of geometric detail

The scheduler switches to fine detail at an upper error threshold and to coarse
detail at a lower one. A Lipschitz true error signal and bounded measurement
noise give a positive time between opposite switches when the threshold gap
exceeds twice the noise. These are switch-count and signal contracts, not GPU
latency or a proof that a real measured error signal satisfies the premises.
-/

namespace FractalSync.TemporalLODHysteresis
open scoped NNReal


/-- The two presentation detail states. -/
inductive Detail where
  | coarse
  | fine
  deriving DecidableEq

/-- Exact hysteresis update; equality triggers a switch at either threshold. -/
noncomputable def step (low high measured : ℝ) : Detail → Detail
  | .coarse => if high ≤ measured then .fine else .coarse
  | .fine => if measured ≤ low then .coarse else .fine

/-- A refinement event witnesses crossing the upper threshold. -/
theorem refine_iff (low high measured : ℝ) :
    step low high measured .coarse = .fine ↔ high ≤ measured := by
  simp [step]

/-- A coarsening event witnesses crossing the lower threshold. -/
theorem coarsen_iff (low high measured : ℝ) :
    step low high measured .fine = .coarse ↔ measured ≤ low := by
  simp [step]

/-- Inside the open dead band, either previously selected detail state is retained. -/
theorem step_stable_in_band {low high measured : ℝ}
    (hl : low < measured) (hh : measured < high) (q : Detail) :
    step low high measured q = q := by
  cases q
  all_goals simp [step, not_le.mpr hl, not_le.mpr hh]

/-- Bounded measurement errors add at most twice the noise allowance to signal variation. -/
theorem measurement_variation_bound {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) {s t noise : ℝ}
    (hs : |measured s - signal s| ≤ noise) (ht : |measured t - signal t| ≤ noise) :
    |measured s - measured t| ≤ (L : ℝ) * |s - t| + 2 * noise := by
  have htrue : |signal s - signal t| ≤ (L : ℝ) * |s - t| := by
    simpa only [Real.dist_eq] using hL.dist_le_mul s t
  exact abs_le.mpr ⟨by linarith [(abs_le.mp hs).1, (abs_le.mp ht).2, (abs_le.mp htrue).1],
    by linarith [(abs_le.mp hs).2, (abs_le.mp ht).1, (abs_le.mp htrue).2]⟩

/-- A refinement followed by a coarsening requires enough elapsed time to cross
 the dead band, after paying for both endpoint measurement errors. -/
theorem refine_coarsen_separation {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) {s t noise low high : ℝ}
    (hs : |measured s - signal s| ≤ noise) (ht : |measured t - signal t| ≤ noise)
    (hup : step low high (measured s) .coarse = .fine)
    (hdown : step low high (measured t) .fine = .coarse) :
    high - low - 2 * noise ≤ (L : ℝ) * |s - t| := by
  have h := measurement_variation_bound hL hs ht
  linarith [(refine_iff low high (measured s)).mp hup,
    (coarsen_iff low high (measured t)).mp hdown, le_abs_self (measured s - measured t)]

/-- The same separation holds when a coarsening is followed by a refinement. -/
theorem coarsen_refine_separation {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) {s t noise low high : ℝ}
    (hs : |measured s - signal s| ≤ noise) (ht : |measured t - signal t| ≤ noise)
    (hdown : step low high (measured s) .fine = .coarse)
    (hup : step low high (measured t) .coarse = .fine) :
    high - low - 2 * noise ≤ (L : ℝ) * |s - t| := by
  simpa only [abs_sub_comm] using refine_coarsen_separation hL ht hs hup hdown

/-- The only possible changed presentation state. -/
def other : Detail → Detail
  | .coarse => .fine
  | .fine => .coarse

/-- For two detail states, any change is exactly a transition to the other state. -/
theorem changed_iff_other (low high measured : ℝ) (q : Detail) :
    step low high measured q ≠ q ↔ step low high measured q = other q := by
  cases q
  all_goals simp [step, other]

/-- Consecutive actual state reversals have a certified minimum signal-travel time. -/
theorem successive_switches_separation {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) {s t noise low high : ℝ}
    (hs : |measured s - signal s| ≤ noise) (ht : |measured t - signal t| ≤ noise)
    (q : Detail) (hfirst : step low high (measured s) q ≠ q)
    (hsecond : step low high (measured t) (step low high (measured s) q) ≠
      step low high (measured s) q) :
    high - low - 2 * noise ≤ (L : ℝ) * |s - t| := by
  cases q
  case coarse =>
    have hc : step low high (measured s) .coarse = .fine :=
      (changed_iff_other low high (measured s) .coarse).mp hfirst
    rw [hc] at hsecond
    exact refine_coarsen_separation hL hs ht hc
      ((changed_iff_other low high (measured t) .fine).mp hsecond)
  case fine =>
    have hc : step low high (measured s) .fine = .coarse :=
      (changed_iff_other low high (measured s) .fine).mp hfirst
    rw [hc] at hsecond
    exact coarsen_refine_separation hL hs ht hc
      ((changed_iff_other low high (measured t) .coarse).mp hsecond)

/-- With a positive signal-rate bound, the threshold gap gives an explicit dwell time.
It is positive when `high - low > 2 * noise`. -/
theorem successive_switches_dwell {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) (hLp : 0 < (L : ℝ)) {s t noise low high : ℝ}
    (hst : s ≤ t) (hs : |measured s - signal s| ≤ noise)
    (ht : |measured t - signal t| ≤ noise) (q : Detail)
    (hfirst : step low high (measured s) q ≠ q)
    (hsecond : step low high (measured t) (step low high (measured s) q) ≠
      step low high (measured s) q) :
    (high - low - 2 * noise) / (L : ℝ) ≤ t - s := by
  apply (div_le_iff₀ hLp).2
  simpa only [abs_sub_comm s t, abs_of_nonneg (sub_nonneg.mpr hst), mul_comm] using
    successive_switches_separation hL hs ht q hfirst hsecond

/-- The total time required by a finite event-indexed switch trace grows linearly
in its number of intervals. `n + 1` actual switches create `n` such intervals. -/
theorem switch_trace_time_bound {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) (time : ℕ → ℝ) (state : ℕ → Detail)
    (htime : Monotone time) (noise low high : ℝ) (n : ℕ)
    (hnoise : ∀ k ≤ n, |measured (time k) - signal (time k)| ≤ noise)
    (hupdate : ∀ k ≤ n, step low high (measured (time k)) (state k) = state (k + 1))
    (hchanged : ∀ k ≤ n, state (k + 1) ≠ state k) :
    (n : ℝ) * (high - low - 2 * noise) ≤ (L : ℝ) * (time n - time 0) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hprev := ih
      (fun k hk => hnoise k (Nat.le_trans hk (Nat.le_succ n)))
      (fun k hk => hupdate k (Nat.le_trans hk (Nat.le_succ n)))
      (fun k hk => hchanged k (Nat.le_trans hk (Nat.le_succ n)))
    have hnext := successive_switches_separation (low := low) (high := high) hL
      (hnoise n (Nat.le_succ n)) (hnoise (n + 1) le_rfl) (state n)
      (by simpa only [hupdate n (Nat.le_succ n)] using hchanged n (Nat.le_succ n))
      (by simpa only [hupdate n (Nat.le_succ n), hupdate (n + 1) le_rfl] using
        hchanged (n + 1) le_rfl)
    rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (htime (Nat.le_succ n)))] at hnext
    push_cast
    nlinarith

/-- At most `1 + L*T/(high-low-2*noise)` switches can fit in a window of length `T`.
The statement counts the `n` intervals between the `n+1` events. -/
theorem switch_trace_count_bound {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) (time : ℕ → ℝ) (state : ℕ → Detail)
    (htime : Monotone time) (noise low high T : ℝ) (n : ℕ)
    (hgap : 0 < high - low - 2 * noise) (hwindow : time n - time 0 ≤ T)
    (hnoise : ∀ k ≤ n, |measured (time k) - signal (time k)| ≤ noise)
    (hupdate : ∀ k ≤ n, step low high (measured (time k)) (state k) = state (k + 1))
    (hchanged : ∀ k ≤ n, state (k + 1) ≠ state k) :
    (n : ℝ) ≤ (L : ℝ) * T / (high - low - 2 * noise) := by
  exact (le_div_iff₀ hgap).2 ((switch_trace_time_bound hL time state htime noise low high n
    hnoise hupdate hchanged).trans (mul_le_mul_of_nonneg_left hwindow L.2))

/-- An infinite sequence of actual reversals cannot accumulate in finite time
under a strict noise-adjusted dead band. This includes the zero-rate case. -/
theorem no_finite_time_switch_accumulation {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) (time : ℕ → ℝ) (state : ℕ → Detail)
    (htime : Monotone time) (noise low high : ℝ)
    (hgap : 0 < high - low - 2 * noise)
    (hnoise : ∀ k, |measured (time k) - signal (time k)| ≤ noise)
    (hupdate : ∀ k, step low high (measured (time k)) (state k) = state (k + 1))
    (hchanged : ∀ k, state (k + 1) ≠ state k) :
    ¬ ∃ T : ℝ, ∀ n, time n - time 0 ≤ T := by
  rintro ⟨T, hT⟩
  obtain ⟨n, hn⟩ := exists_nat_gt ((L : ℝ) * T / (high - low - 2 * noise))
  exact (not_lt_of_ge (switch_trace_count_bound hL time state htime noise low high T n
    hgap (hT n) (fun k _ => hnoise k) (fun k _ => hupdate k) (fun k _ => hchanged k))) hn

end FractalSync.TemporalLODHysteresis
