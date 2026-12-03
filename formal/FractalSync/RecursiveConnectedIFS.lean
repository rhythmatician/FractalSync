import FractalSync.RecursiveContraction
import FractalSync.RecursiveConnectedLimit
import Mathlib.Topology.EMetricSpace.Paracompact

/-!
# Connectedness from overlap for two contractive generators

Construct nested compact connected approximants. Their points approach the
actual invariant set at the explicit rate `s^n * diam K`, which identifies the
intersection without assuming a connectedness conclusion.
-/

open Set Filter
open scoped Topology NNReal

namespace FractalSync.RecursiveArchitecture

variable {E : Type*}

def twoMapImage (T : Bool → E → E) (S : Set E) : Set E := T true '' S ∪ T false '' S

def twoMapStage (T : Bool → E → E) (K : Set E) : ℕ → Set E
  | 0 => K
  | n + 1 => twoMapImage T (twoMapStage T K n)

theorem mem_twoMapImage_iff (T : Bool → E → E) (S : Set E) (x : E) :
    x ∈ twoMapImage T S ↔ ∃ i y, y ∈ S ∧ T i y = x := by
  simp only [twoMapImage, Set.mem_union, Set.mem_image, Bool.exists_bool, or_comm]

theorem twoMapImage_mono (T : Bool → E → E) : Monotone (twoMapImage T) := by
  intro A B hAB
  exact Set.union_subset_union (Set.image_mono hAB) (Set.image_mono hAB)

theorem invariant_subset_twoMapStage (T : Bool → E → E) (A K : Set E)
    (hA : A = twoMapImage T A) (hAK : A ⊆ K) (n : ℕ) :
    A ⊆ twoMapStage T K n := by
  induction n with
  | zero => exact hAK
  | succ n ih => exact hA.le.trans (twoMapImage_mono T ih)

theorem twoMapStage_antitone (T : Bool → E → E) (K : Set E)
    (hK : twoMapImage T K ⊆ K) : Antitone (twoMapStage T K) := by
  apply antitone_nat_of_succ_le
  intro n
  induction n with
  | zero => exact hK
  | succ n ih => exact twoMapImage_mono T ih

variable [MetricSpace E]

theorem twoMapStage_near_invariant (T : Bool → E → E) (s : ℝ≥0) (A K : Set E)
    (hT : ∀ i, LipschitzWith s (T i)) (hA : A = twoMapImage T A)
    (hne : A.Nonempty) (hAK : A ⊆ K) (hK : Bornology.IsBounded K)
    (n : ℕ) {x : E} (hx : x ∈ twoMapStage T K n) :
    ∃ y ∈ A, dist x y ≤ (s : ℝ) ^ n * Metric.diam K := by
  induction n generalizing x with
  | zero =>
    obtain ⟨y, hy⟩ := hne
    exact ⟨y, hy, by simpa only [pow_zero, one_mul] using
      Metric.dist_le_diam_of_mem hK hx (hAK hy)⟩
  | succ n ih =>
    obtain ⟨i, u, hu, rfl⟩ := (mem_twoMapImage_iff T (twoMapStage T K n) x).mp hx
    obtain ⟨y, hy, huy⟩ := ih hu
    refine ⟨T i y, hA.ge ((mem_twoMapImage_iff T A (T i y)).mpr ⟨i, y, hy, rfl⟩), ?_⟩
    simpa only [pow_succ, mul_assoc, mul_left_comm, mul_comm] using
      (hT i).dist_le_mul_of_le huy

/-- The nested approximants have exactly the given closed invariant set as
their intersection; closeness is derived from contraction. -/
theorem iInter_twoMapStage_eq (T : Bool → E → E) (s : ℝ≥0) (A K : Set E)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1)
    (hA : A = twoMapImage T A) (hclosed : IsClosed A) (hne : A.Nonempty)
    (hAK : A ⊆ K) (hK : Bornology.IsBounded K) :
    (⋂ n, twoMapStage T K n) = A := by
  apply Set.Subset.antisymm
  · intro x hx
    apply (hclosed.mem_iff_infDist_zero hne).mpr
    have hbound (n : ℕ) : Metric.infDist x A ≤ (s : ℝ) ^ n * Metric.diam K := by
      obtain ⟨y, hy, hxy⟩ := twoMapStage_near_invariant T s A K hT hA hne hAK hK n
        ((Set.mem_iInter.mp hx) n)
      exact (Metric.infDist_le_dist_of_mem hy).trans hxy
    have hzero : Tendsto (fun n => (s : ℝ) ^ n * Metric.diam K) atTop (𝓝 0) := by
      simpa only [zero_mul] using
        (tendsto_pow_atTop_nhds_zero_of_lt_one s.2 (show (s : ℝ) < 1 from hs)).mul_const
          (Metric.diam K)
    exact le_antisymm (le_of_tendsto_of_tendsto' tendsto_const_nhds hzero hbound)
      Metric.infDist_nonneg
  · exact Set.subset_iInter (fun n => invariant_subset_twoMapStage T A K hA hAK n)


theorem isCompact_twoMapStage (T : Bool → E → E) (K : Set E)
    (hT : ∀ i, Continuous (T i)) (hK : IsCompact K) (n : ℕ) :
    IsCompact (twoMapStage T K n) := by
  induction n with
  | zero => exact hK
  | succ n ih => exact (ih.image (hT true)).union (ih.image (hT false))


theorem isConnected_twoMapStage (T : Bool → E → E) (A K : Set E)
    (hT : ∀ i, Continuous (T i)) (hA : A = twoMapImage T A)
    (hAK : A ⊆ K) (hK : IsConnected K)
    (hoverlap : (T true '' A ∩ T false '' A).Nonempty) (n : ℕ) :
    IsConnected (twoMapStage T K n) := by
  induction n with
  | zero => exact hK
  | succ n ih =>
    have hsubset := invariant_subset_twoMapStage T A K hA hAK n
    have hOverlapN := hoverlap.mono
      (Set.inter_subset_inter (Set.image_mono hsubset) (Set.image_mono hsubset))
    exact IsConnected.union hOverlapN (ih.image _ (hT true).continuousOn)
      (ih.image _ (hT false).continuousOn)


/-- A nonempty closed invariant set for two strict contractions is connected
when its two pieces overlap and it lies in an invariant compact connected
starting set. The conclusion follows from constructed approximants. -/
theorem isConnected_invariant_of_twoMap_overlap (T : Bool → E → E) (s : ℝ≥0)
    (A K : Set E) (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1)
    (hA : A = twoMapImage T A) (hclosed : IsClosed A) (hne : A.Nonempty)
    (hAK : A ⊆ K) (hKcompact : IsCompact K) (hKconnected : IsConnected K)
    (hKinv : twoMapImage T K ⊆ K)
    (hoverlap : (T true '' A ∩ T false '' A).Nonempty) : IsConnected A := by
  rw [← iInter_twoMapStage_eq T s A K hT hs hA hclosed hne hAK hKcompact.isBounded]
  exact FractalSync.RecursiveTopology.isConnected_iInter_of_nested_compact
    (twoMapStage T K) (isCompact_twoMapStage T K (fun i => (hT i).continuous) hKcompact)
    (twoMapStage_antitone T K hKinv)
    (isConnected_twoMapStage T A K (fun i => (hT i).continuous) hA hAK hKconnected hoverlap)

end FractalSync.RecursiveArchitecture
