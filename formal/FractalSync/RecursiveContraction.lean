import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.Normed.Group.Basic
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

/-- Prefix an infinite recursive address by one generator. -/
def prependAddress (i : I) (a : ℕ → I) : ℕ → I
  | 0 => i
  | n + 1 => a n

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

/-- All limits of infinite recursive addresses. This definition does not
silently assert existence, compactness, connectedness, or solid thickness. -/
def recursiveLimitSet (T : I → E → E) (seed : E) : Set E :=
  {y | ∃ a : ℕ → I, Tendsto (fun n => addressPrefix T n a seed) atTop (𝓝 y)}

/-- Geometry obtained by evaluating each address only to depth `n`. -/
def recursiveApproximation (T : I → E → E) (seed : E) (n : ℕ) : Set E :=
  Set.range (fun a : ℕ → I => addressPrefix T n a seed)

/-- Each infinite point has a finite representative, and every finite point
has an actual infinite continuation with the same quantitative error. -/
theorem recursiveApproximation_matches [CompleteSpace E] (T : I → E → E) (s : ℝ≥0)
    (B : ℝ) (seed : E) (hT : ∀ i, LipschitzWith s (T i))
    (hs : s < 1) (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ) :
    (∀ x ∈ recursiveLimitSet T seed, ∃ y ∈ recursiveApproximation T seed n,
      dist x y ≤ B * (s : ℝ) ^ n / (1 - s)) ∧
    (∀ y ∈ recursiveApproximation T seed n, ∃ x ∈ recursiveLimitSet T seed,
      dist y x ≤ B * (s : ℝ) ^ n / (1 - s)) := by
  refine ⟨?_, ?_⟩
  · rintro x ⟨a, ha⟩
    refine ⟨addressPrefix T n a seed, Set.mem_range_self a, ?_⟩
    simpa only [dist_comm] using dist_le_of_le_geometric_of_tendsto (s : ℝ) B hs
      (fun k => addressPrefix_increment T s B seed hT hB k a) ha n
  · rintro y ⟨a, rfl⟩
    obtain ⟨x, hx, hbound⟩ := exists_address_limit T s B seed hT hs hB a
    exact ⟨x, ⟨a, hx⟩, hbound n⟩

/-- The Hausdorff error is finite and decays geometrically, including for
infinite alphabets. This extended-distance statement avoids conventions that
assign zero real Hausdorff distance to infinitely separated sets. -/
theorem hausdorffEdist_recursiveApproximation [CompleteSpace E]
    (T : I → E → E) (s : ℝ≥0) (B : ℝ) (seed : E)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1)
    (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ) :
    EMetric.hausdorffEdist (recursiveLimitSet T seed) (recursiveApproximation T seed n) ≤
      ENNReal.ofReal (B * (s : ℝ) ^ n / (1 - s)) := by
  have h := recursiveApproximation_matches T s B seed hT hs hB n
  exact EMetric.hausdorffEdist_le_of_mem_edist
    (fun x hx => (h.1 x hx).imp (fun y hy =>
      ⟨hy.1, by simpa only [edist_dist] using ENNReal.ofReal_le_ofReal hy.2⟩))
    (fun y hy => (h.2 y hy).imp (fun x hx =>
      ⟨hx.1, by simpa only [edist_dist] using ENNReal.ofReal_le_ofReal hx.2⟩))

/-- Real-valued form of the uniform truncation certificate. -/
theorem hausdorffDist_recursiveApproximation [CompleteSpace E]
    (T : I → E → E) (s : ℝ≥0) (B : ℝ) (seed : E)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1) (hB₀ : 0 ≤ B)
    (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ) :
    Metric.hausdorffDist (recursiveLimitSet T seed) (recursiveApproximation T seed n) ≤
      B * (s : ℝ) ^ n / (1 - s) := by
  exact Metric.hausdorffDist_le_of_mem_dist
    (div_nonneg (mul_nonneg hB₀ (pow_nonneg s.2 n))
      (sub_pos.mpr (show (s : ℝ) < 1 from hs)).le)
    (recursiveApproximation_matches T s B seed hT hs hB n).1
    (recursiveApproximation_matches T s B seed hT hs hB n).2

/-- Refinement converges to the address-generated set in actual Hausdorff
distance, rather than merely making a scalar error estimate small. -/
theorem tendsto_hausdorffDist_recursiveApproximation_zero [CompleteSpace E]
    (T : I → E → E) (s : ℝ≥0) (B : ℝ) (seed : E)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1) (hB₀ : 0 ≤ B)
    (hB : ∀ i, dist seed (T i seed) ≤ B) :
    Tendsto (fun n => Metric.hausdorffDist (recursiveLimitSet T seed)
      (recursiveApproximation T seed n)) atTop (𝓝 0) := by
  refine squeeze_zero (fun _ => Metric.hausdorffDist_nonneg)
    (fun n => hausdorffDist_recursiveApproximation T s B seed hT hs hB₀ hB n) ?_
  simpa only [mul_zero, zero_div] using
    ((tendsto_pow_atTop_nhds_zero_of_lt_one s.2 (show (s : ℝ) < 1 from hs)).const_mul B).div_const
      (1 - (s : ℝ))

/-- The seed's influence vanishes under refinement of the same address. -/
theorem tendsto_addressPrefix_dist_zero (T : I → E → E) (s : ℝ≥0)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1) (a : ℕ → I) (x y : E) :
    Tendsto (fun n => dist (addressPrefix T n a x) (addressPrefix T n a y))
      atTop (𝓝 0) := by
  refine squeeze_zero (fun _ => dist_nonneg)
    (fun n => (addressPrefix_lipschitz T s hT n a).dist_le_mul x y) ?_
  simpa only [NNReal.coe_pow, zero_mul] using
    (tendsto_pow_atTop_nhds_zero_of_lt_one s.2 (show (s : ℝ) < 1 from hs)).mul_const
      (dist x y)

/-- The generated infinite geometry is independent of the arbitrary seed. -/
theorem recursiveLimitSet_seed_independent (T : I → E → E) (s : ℝ≥0)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1) (x y : E) :
    recursiveLimitSet T x = recursiveLimitSet T y := by
  ext z
  exact ⟨fun ⟨a, ha⟩ => ⟨a, ha.congr_dist (tendsto_addressPrefix_dist_zero T s hT hs a x y)⟩,
    fun ⟨a, ha⟩ => ⟨a, ha.congr_dist (tendsto_addressPrefix_dist_zero T s hT hs a y x)⟩⟩

/-- A uniform root enclosure suitable for a single hereditary-clearance test. -/
theorem recursiveLimitSet_subset_closedBall (T : I → E → E) (s : ℝ≥0)
    (B : ℝ) (seed : E) (hT : ∀ i, LipschitzWith s (T i))
    (hs : s < 1) (hB : ∀ i, dist seed (T i seed) ≤ B) :
    recursiveLimitSet T seed ⊆ Metric.closedBall seed (B / (1 - s)) := by
  rintro x ⟨a, ha⟩
  simpa only [Metric.mem_closedBall, addressPrefix, dist_comm] using
    dist_le_of_le_geometric_of_tendsto₀ (s : ℝ) B hs
      (fun n => addressPrefix_increment T s B seed hT hB n a) ha

/-- Applying a generator to an address limit prepends that generator. -/
theorem generator_maps_recursiveLimitSet (T : I → E → E) (s : ℝ≥0) (seed : E)
    (hT : ∀ i, LipschitzWith s (T i)) (i : I) :
    MapsTo (T i) (recursiveLimitSet T seed) (recursiveLimitSet T seed) := by
  rintro x ⟨a, ha⟩
  refine ⟨prependAddress i a, (tendsto_add_atTop_iff_nat 1).1 ?_⟩
  exact ((hT i).continuous.tendsto x).comp ha

/-- The constructed infinite set satisfies the actual IFS fixed-set identity.
This does not imply that the set is connected or a traversable solid. -/
theorem recursiveLimitSet_fixed [CompleteSpace E] (T : I → E → E) (s : ℝ≥0)
    (B : ℝ) (seed : E) (hT : ∀ i, LipschitzWith s (T i))
    (hs : s < 1) (hB : ∀ i, dist seed (T i seed) ≤ B) :
    recursiveLimitSet T seed = ⋃ i, T i '' recursiveLimitSet T seed := by
  apply Set.Subset.antisymm
  · rintro x ⟨a, ha⟩
    obtain ⟨y, hy, _⟩ := exists_address_limit T s B seed hT hs hB (fun k => a (k + 1))
    have heq : T (a 0) y = x := tendsto_nhds_unique
      (((hT (a 0)).continuous.tendsto y).comp hy)
      ((tendsto_add_atTop_iff_nat 1).2 ha)
    exact Set.mem_iUnion.mpr ⟨a 0, y, ⟨fun k => a (k + 1), hy⟩, heq⟩
  · intro x hx
    obtain ⟨i, y, hy, rfl⟩ := Set.mem_iUnion.mp hx
    exact generator_maps_recursiveLimitSet T s seed hT i hy

section CommonOffsets

variable {V : Type*} [NormedAddCommGroup V]

/-- Thickening both geometries by the same offset set preserves a certified
two-sided approximation. Taking `K = closedBall 0 radius` gives solid tubes. -/
theorem hausdorffDist_commonOffset_of_matching (A C K : Set V) (error : ℝ)
    (he : 0 ≤ error)
    (hAC : ∀ a ∈ A, ∃ c ∈ C, dist a c ≤ error)
    (hCA : ∀ c ∈ C, ∃ a ∈ A, dist c a ≤ error) :
    Metric.hausdorffDist (Set.image2 (· + ·) A K) (Set.image2 (· + ·) C K) ≤ error := by
  apply Metric.hausdorffDist_le_of_mem_dist he
  · rintro x ⟨a, ha, k, hk, rfl⟩
    obtain ⟨c, hc, hdist⟩ := hAC a ha
    exact ⟨c + k, ⟨c, hc, k, hk, rfl⟩,
      by simpa only [dist_eq_norm, add_sub_add_right_eq_sub] using hdist⟩
  · rintro x ⟨c, hc, k, hk, rfl⟩
    obtain ⟨a, ha, hdist⟩ := hCA c hc
    exact ⟨a + k, ⟨a, ha, k, hk, rfl⟩,
      by simpa only [dist_eq_norm, add_sub_add_right_eq_sub] using hdist⟩

/-- A separate, explicit solid-geometry contract: use the same offset shape
at finite and infinite depth. Arbitrary depth-dependent meshing is not covered. -/
theorem hausdorffDist_thickened_recursiveApproximation [CompleteSpace V]
    (T : I → V → V) (s : ℝ≥0) (B : ℝ) (seed : V) (K : Set V)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1) (hB₀ : 0 ≤ B)
    (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ) :
    Metric.hausdorffDist (Set.image2 (· + ·) (recursiveLimitSet T seed) K)
      (Set.image2 (· + ·) (recursiveApproximation T seed n) K) ≤
      B * (s : ℝ) ^ n / (1 - s) := by
  exact hausdorffDist_commonOffset_of_matching _ _ K _
    (div_nonneg (mul_nonneg hB₀ (pow_nonneg s.2 n))
      (sub_pos.mpr (show (s : ℝ) < 1 from hs)).le)
    (recursiveApproximation_matches T s B seed hT hs hB n).1
    (recursiveApproximation_matches T s B seed hT hs hB n).2

end CommonOffsets

end FractalSync.RecursiveArchitecture
