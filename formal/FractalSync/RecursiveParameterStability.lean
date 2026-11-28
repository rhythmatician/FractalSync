import FractalSync.RecursiveContraction
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Morphology perturbations of recursive architecture

Issue #283: one-step generator perturbations are amplified by at most
`1 / (1 - s)` when one family is uniformly `s`-contractive. The perturbation
certificate is needed only on an invariant set of the comparison family.
-/

open Set Filter
open scoped Topology NNReal

namespace FractalSync.RecursiveArchitecture

variable {E I : Type*} [MetricSpace E]

omit [MetricSpace E] in
theorem addressPrefix_mem (T : I → E → E) (S : Set E)
    (hT : ∀ i, MapsTo (T i) S S) (n : ℕ) (a : ℕ → I) {x : E} (hx : x ∈ S) :
    addressPrefix T n a x ∈ S := by
  induction n generalizing a with
  | zero => exact hx
  | succ n ih => exact hT (a 0) (ih (fun k => a (k + 1)))

/-- A depth-independent perturbation bound for finite recursive geometry.
Only `U` must preserve `S`; `T` is compared to `U` at points in that set. -/
theorem addressPrefix_perturbation (T U : I → E → E) (s : ℝ≥0) (delta : ℝ)
    (S : Set E) (hT : ∀ i, LipschitzWith s (T i)) (hU : ∀ i, MapsTo (U i) S S)
    (hs : s < 1) (hd : 0 ≤ delta)
    (hdelta : ∀ i x, x ∈ S → dist (T i x) (U i x) ≤ delta)
    (n : ℕ) (a : ℕ → I) {seed : E} (hseed : seed ∈ S) :
    dist (addressPrefix T n a seed) (addressPrefix U n a seed) ≤ delta / (1 - s) := by
  induction n generalizing a with
  | zero => simpa only [addressPrefix, dist_self] using
      div_nonneg hd (sub_pos.mpr (show (s : ℝ) < 1 from hs)).le
  | succ n ih =>
    have hstep := (dist_triangle
      (T (a 0) (addressPrefix T n (fun k => a (k + 1)) seed))
      (T (a 0) (addressPrefix U n (fun k => a (k + 1)) seed))
      (U (a 0) (addressPrefix U n (fun k => a (k + 1)) seed))).trans
      (add_le_add ((hT (a 0)).dist_le_mul_of_le (ih (fun k => a (k + 1))))
        (hdelta (a 0) _ (addressPrefix_mem U S hU n (fun k => a (k + 1)) hseed)))
    convert hstep using 1
    field_simp [ne_of_gt (sub_pos.mpr (show (s : ℝ) < 1 from hs))]
    ring

/-- The same bound controls the actual infinite recursive architecture.
Existence of these limits is provided by `exists_address_limit` when the seed
displacement bounds hold. -/
theorem address_limit_perturbation (T U : I → E → E) (s : ℝ≥0) (delta : ℝ)
    (S : Set E) (hT : ∀ i, LipschitzWith s (T i)) (hU : ∀ i, MapsTo (U i) S S)
    (hs : s < 1) (hd : 0 ≤ delta)
    (hdelta : ∀ i x, x ∈ S → dist (T i x) (U i x) ≤ delta)
    (a : ℕ → I) {seed x y : E} (hseed : seed ∈ S)
    (hx : Tendsto (fun n => addressPrefix T n a seed) atTop (𝓝 x))
    (hy : Tendsto (fun n => addressPrefix U n a seed) atTop (𝓝 y)) :
    dist x y ≤ delta / (1 - s) := by
  exact le_of_tendsto' (hx.dist hy)
    (fun n => addressPrefix_perturbation T U s delta S hT hU hs hd hdelta n a hseed)

/-- Spatially local parameter certificates produce a globally Lipschitz
address-limit map. Time may itself be the parameter, giving a temporal motion
bound suitable for continuous-clearance certificates. -/
theorem address_limit_parameter_lipschitz {P : Type*} [PseudoMetricSpace P]
    (T : P → I → E → E) (s L : ℝ≥0) (S : Set E) (seed : E)
    (hT : ∀ p i, LipschitzWith s (T p i))
    (hS : ∀ p i, MapsTo (T p i) S S) (hs : s < 1) (hseed : seed ∈ S)
    (hparam : ∀ p q i x, x ∈ S → dist (T p i x) (T q i x) ≤ L * dist p q)
    (a : ℕ → I) (X : P → E)
    (hX : ∀ p, Tendsto (fun n => addressPrefix (T p) n a seed) atTop (𝓝 (X p))) :
    LipschitzWith (L / (1 - s)) X := by
  apply LipschitzWith.of_dist_le_mul
  intro p q
  simpa only [NNReal.coe_div, NNReal.coe_sub hs.le, NNReal.coe_one, div_mul_eq_mul_div] using
    address_limit_perturbation (T p) (T q) s (L * dist p q) S (hT p) (hS q) hs
      (mul_nonneg L.2 dist_nonneg) (hparam p q) a hseed (hX p) (hX q)

/-- The whole generated world varies at the same controlled rate in Hausdorff
distance. Seed displacement bounds may vary with the parameter. -/
theorem hausdorffDist_recursiveLimitSet_parameter [CompleteSpace E]
    {P : Type*} [PseudoMetricSpace P] (T : P → I → E → E)
    (s L : ℝ≥0) (B : P → ℝ) (S : Set E) (seed : E)
    (hT : ∀ p i, LipschitzWith s (T p i))
    (hS : ∀ p i, MapsTo (T p i) S S) (hs : s < 1) (hseed : seed ∈ S)
    (hB : ∀ p i, dist seed (T p i seed) ≤ B p)
    (hparam : ∀ p q i x, x ∈ S → dist (T p i x) (T q i x) ≤ L * dist p q)
    (p q : P) :
    Metric.hausdorffDist (recursiveLimitSet (T p) seed) (recursiveLimitSet (T q) seed) ≤
      (L : ℝ) * dist p q / (1 - s) := by
  apply Metric.hausdorffDist_le_of_mem_dist
    (div_nonneg (mul_nonneg L.2 dist_nonneg)
      (sub_pos.mpr (show (s : ℝ) < 1 from hs)).le)
  · rintro x ⟨a, ha⟩
    obtain ⟨y, hy, _⟩ := exists_address_limit (T q) s (B q) seed (hT q) hs (hB q) a
    exact ⟨y, ⟨a, hy⟩, address_limit_perturbation (T p) (T q) s (L * dist p q)
      S (hT p) (hS q) hs (mul_nonneg L.2 dist_nonneg) (hparam p q) a hseed ha hy⟩
  · rintro y ⟨a, ha⟩
    obtain ⟨x, hx, _⟩ := exists_address_limit (T p) s (B p) seed (hT p) hs (hB p) a
    exact ⟨x, ⟨a, hx⟩, by simpa only [dist_comm] using
      (address_limit_perturbation (T p) (T q) s (L * dist p q)
        S (hT p) (hS q) hs (mul_nonneg L.2 dist_nonneg) (hparam p q) a hseed hx ha)⟩

end FractalSync.RecursiveArchitecture
