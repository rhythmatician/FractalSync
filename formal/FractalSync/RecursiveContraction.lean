import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Tactic.Positivity

/-!
# Uniformly contractive recursive architecture

Research for issue #283. Finite address prefixes converge in a complete metric
space under one uniform contraction constant and a uniform displacement bound
at one seed. The resulting geometric error is a statement about the generated
sets themselves, not about their appearance or a floating-point renderer.
-/

open Set Filter
open scoped Topology NNReal

namespace FractalSync.RecursiveArchitecture

variable {E I : Type*}

/-- Apply the first `n` generators of an infinite address, outermost first. -/
def addressPrefix (T : I → E → E) : ℕ → (ℕ → I) → E → E
  | 0, _, x => x
  | n + 1, a, x => T (a 0) (addressPrefix T n (fun k => a (k + 1)) x)

variable [MetricSpace E]

theorem addressPrefix_lipschitz (T : I → E → E) (s : ℝ≥0)
    (hT : ∀ i, LipschitzWith s (T i)) (n : ℕ) (a : ℕ → I) :
    LipschitzWith (s ^ n) (addressPrefix T n a) := by
  induction n generalizing a with
  | zero => exact LipschitzWith.id
  | succ n ih =>
    simpa only [pow_succ, mul_comm] using
      (hT (a 0)).comp (ih (fun k => a (k + 1)))

theorem addressPrefix_increment (T : I → E → E) (s : ℝ≥0) (B : ℝ) (seed : E)
    (hT : ∀ i, LipschitzWith s (T i))
    (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ) (a : ℕ → I) :
    dist (addressPrefix T n a seed) (addressPrefix T (n + 1) a seed) ≤
      B * (s : ℝ) ^ n := by
  induction n generalizing a with
  | zero => simpa only [addressPrefix, pow_zero, mul_one] using hB (a 0)
  | succ n ih =>
    simpa only [pow_succ, mul_assoc, mul_left_comm, mul_comm] using
      (hT (a 0)).dist_le_mul_of_le (ih (fun k => a (k + 1)))

/-- Every infinite branch has a genuine limit, with a uniform error certificate
for every finite depth. No finite branching or compactness premise is needed. -/
theorem exists_address_limit [CompleteSpace E] (T : I → E → E) (s : ℝ≥0)
    (B : ℝ) (seed : E) (hT : ∀ i, LipschitzWith s (T i))
    (hs : s < 1) (hB : ∀ i, dist seed (T i seed) ≤ B) (a : ℕ → I) :
    ∃ y, Tendsto (fun n => addressPrefix T n a seed) atTop (𝓝 y) ∧
      ∀ n, dist (addressPrefix T n a seed) y ≤ B * (s : ℝ) ^ n / (1 - s) := by
  obtain ⟨y, hy⟩ := cauchySeq_tendsto_of_complete
    (cauchySeq_of_le_geometric (s : ℝ) B hs
      (fun n => addressPrefix_increment T s B seed hT hB n a))
  exact ⟨y, hy, dist_le_of_le_geometric_of_tendsto (s : ℝ) B hs
    (fun n => addressPrefix_increment T s B seed hT hB n a) hy⟩

end FractalSync.RecursiveArchitecture
