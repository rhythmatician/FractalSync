import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Topology.Instances.Real.Lemmas

/-!
# Conditional obstructions to morphology regularization

If an output stays a positive distance from its limiting-parameter output
along a sequence, a parameter distance tending to zero on that sequence
cannot support a finite Lipschitz output bound. An eventually bounded
multiple of the original parameter distance is one sufficient condition
for that convergence.

These are generic implications from an explicit separated-sequence
hypothesis. They do not establish a discontinuity of any Julia-set family.
-/

namespace FractalSync.JuliaMorphology

open Filter
open scoped Topology

/-- A separated output sequence cannot obey a finite Lipschitz bound in
any parameter distance that vanishes along the same sequence. -/
theorem no_eventual_lipschitz_bound_of_separated_sequence
    {P Y : Type*} [PseudoMetricSpace Y] (f : P → Y) (ρ : P → P → ℝ)
    {c : P} {seq : ℕ → P}
    (hρ : Tendsto (fun n => ρ (seq n) c) atTop (𝓝 0))
    {ε : ℝ} (hε : 0 < ε)
    (hsep : ∀ᶠ n in atTop, ε ≤ dist (f (seq n)) (f c)) (K : ℝ) :
    ¬ (∀ᶠ n in atTop, dist (f (seq n)) (f c) ≤ K * ρ (seq n) c) := by
  intro hbound
  have hlim : Tendsto (fun n => K * ρ (seq n) c) atTop (𝓝 0) := by
    simpa only [mul_zero] using hρ.const_mul K
  exact hε.not_ge (ge_of_tendsto hlim
    ((hsep.and hbound).mono (fun _ h => h.1.trans h.2)))

/-- A nonnegative parameter distance eventually bounded by a fixed multiple
of the original distance cannot remove a separated-sequence discontinuity.
Only the stated bound on the witnessing sequence is required. -/
theorem no_bounded_distance_control_of_separated_sequence
    {P Y : Type*} [PseudoMetricSpace P] [PseudoMetricSpace Y]
    (f : P → Y) (ρ : P → P → ℝ) {c : P} {seq : ℕ → P}
    (hseq : Tendsto seq atTop (𝓝 c))
    (hρnonneg : ∀ᶠ n in atTop, 0 ≤ ρ (seq n) c) (C : ℝ)
    (hρupper : ∀ᶠ n in atTop, ρ (seq n) c ≤ C * dist (seq n) c)
    {ε : ℝ} (hε : 0 < ε)
    (hsep : ∀ᶠ n in atTop, ε ≤ dist (f (seq n)) (f c)) (K : ℝ) :
    ¬ (∀ᶠ n in atTop, dist (f (seq n)) (f c) ≤ K * ρ (seq n) c) := by
  have hlim : Tendsto (fun n => C * dist (seq n) c) atTop (𝓝 0) := by
    simpa only [dist_self, mul_zero] using
      (hseq.dist (tendsto_const_nhds (x := c))).const_mul C
  exact no_eventual_lipschitz_bound_of_separated_sequence f ρ
    (squeeze_zero' hρnonneg hρupper hlim) hε hsep K

end FractalSync.JuliaMorphology
