import FractalSync.JuliaCantorCoding
import FractalSync.JuliaCantorFrontier
import FractalSync.JuliaDistanceImage

/-!
# Unconditional morphology bounds on the certified Cantor parameter patch

The symbolic coding is constructed and proved exhaustive. Matching the same
address at two parameters therefore bounds the actual whole Julia sets, not
just a supplied collection of landmarks. The rendering theorem applies to the
explicit distance-field observable from `JuliaDistanceImage`.
-/

namespace FractalSync.JuliaCantorMorphology

open Set
open scoped NNReal
open FractalSync.QuadraticJuliaSet
open FractalSync.JuliaCantorRectangle
open FractalSync.JuliaCantorCoding
open FractalSync.JuliaCantorFrontier
open FractalSync.JuliaMorphology

theorem range_addressPoint_julia {c : ℂ} (hc : c ∈ parameterPatch) :
    Set.range (addressPoint c) = julia c := by
  exact (range_addressPoint hc).trans (julia_eq_filledJulia hc).symm

theorem nonempty_julia {c : ℂ} (hc : c ∈ parameterPatch) : (julia c).Nonempty := by
  exact (range_addressPoint_julia hc) ▸ range_nonempty (addressPoint c)

theorem isCompact_julia {c : ℂ} (hc : c ∈ parameterPatch) : IsCompact (julia c) := by
  exact (julia_eq_filledJulia hc).symm ▸ isCompact_filledJulia (norm_parameter_lt_two hc).le

theorem hausdorffEdist_julia_ne_top {c d : ℂ}
    (hc : c ∈ parameterPatch) (hd : d ∈ parameterPatch) :
    EMetric.hausdorffEdist (julia c) (julia d) ≠ ⊤ := by
  exact Metric.hausdorffEdist_ne_top_of_nonempty_of_bounded
    (nonempty_julia hc) (nonempty_julia hd) (isCompact_julia hc).isBounded
    (isCompact_julia hd).isBounded

/-- Uniform control of the actual whole Julia sets on the explicit parameter rectangle. -/
theorem hausdorffDist_julia_le {c d : ℂ}
    (hc : c ∈ parameterPatch) (hd : d ∈ parameterPatch) :
    Metric.hausdorffDist (julia c) (julia d) ≤ 3 * dist c d := by
  rw [← range_addressPoint_julia hc, ← range_addressPoint_julia hd]
  refine Metric.hausdorffDist_le_of_mem_dist (mul_nonneg (by norm_num) dist_nonneg) ?_ ?_
  case refine_2 =>
    exact fun _ ⟨ω, hω⟩ => ⟨addressPoint c ω, mem_range_self ω,
      by simpa only [hω, dist_comm d c] using addressPoint_dist_le hd hc ω⟩
  case refine_1 =>
    exact fun _ ⟨ω, hω⟩ => ⟨addressPoint d ω, mem_range_self ω,
      by simpa only [hω] using addressPoint_dist_le hc hd ω⟩

theorem distanceImage_julia_dist_le {F : Type*} [PseudoMetricSpace F]
    {c d : ℂ} (hc : c ∈ parameterPatch) (hd : d ∈ parameterPatch)
    {ψ : ℝ → F} {K : ℝ≥0} (hψ : LipschitzWith K ψ)
    {r : ℝ} (hr : 0 < r) (x : ℂ) :
    dist (distanceImage ψ r (julia c) x) (distanceImage ψ r (julia d) x) ≤
      (3 * K / r) * dist c d := by
  refine (distanceImage_dist_le_hausdorffDist (hausdorffEdist_julia_ne_top hc hd) hψ hr x).trans ?_
  calc
    _ ≤ ((K : ℝ) / r) * (3 * dist c d) :=
      mul_le_mul_of_nonneg_left (hausdorffDist_julia_le hc hd) (div_nonneg K.2 hr.le)
    _ = (3 * K / r) * dist c d := by ring

theorem distanceImage_julia_grid_dist_le {ι F : Type*} [Fintype ι] [PseudoMetricSpace F]
    (sample : ι → ℂ) {c d : ℂ}
    (hc : c ∈ parameterPatch) (hd : d ∈ parameterPatch)
    {ψ : ℝ → F} {K : ℝ≥0} (hψ : LipschitzWith K ψ)
    {r : ℝ} (hr : 0 < r) :
    dist (fun i => distanceImage ψ r (julia c) (sample i))
      (fun i => distanceImage ψ r (julia d) (sample i)) ≤
        (3 * K / r) * dist c d := by
  exact (dist_pi_le_iff (show 0 ≤ (3 * (K : ℝ) / r) * dist c d by positivity)).2
    (fun i => distanceImage_julia_dist_le hc hd hψ hr (sample i))

/-- Extend a finite Boolean word with a fixed tail; only its first `N` entries
are used by the depth-`N` inverse composition. -/
def extendWord {N : ℕ} (w : Fin N → Bool) (n : ℕ) : Bool :=
  if hn : n < N then w ⟨n, hn⟩ else false

/-- The complete depth-`N` cloud: all Boolean words, with terminal point zero. -/
noncomputable def finiteJuliaApprox (c : ℂ) (N : ℕ) : Finset ℂ := by
  classical
  exact Finset.univ.image (fun w : Fin N → Bool => addressPrefix c (extendWord w) N)

theorem finiteJuliaApprox_eq_range (c : ℂ) (N : ℕ) :
    (finiteJuliaApprox c N : Set ℂ) = Set.range (fun ω => addressPrefix c ω N) := by
  ext x
  simp only [finiteJuliaApprox, Finset.mem_coe, Finset.mem_image, Finset.mem_univ, true_and,
    Set.mem_range]
  refine ⟨fun ⟨w, hw⟩ => ⟨extendWord w, hw⟩, ?_⟩
  exact fun ⟨ω, hω⟩ => ⟨fun n : Fin N => ω n,
    (addressPrefix_congr c N (fun n hn => by simp [extendWord, hn])).trans hω⟩

theorem finiteJuliaApprox_card_le (c : ℂ) (N : ℕ) :
    (finiteJuliaApprox c N).card ≤ 2 ^ N := by
  calc
    _ ≤ (Finset.univ : Finset (Fin N → Bool)).card := Finset.card_image_le
    _ = 2 ^ N := by simp

theorem finiteJuliaApprox_nonempty (c : ℂ) (N : ℕ) :
    (finiteJuliaApprox c N : Set ℂ).Nonempty := by
  exact (finiteJuliaApprox_eq_range c N).symm ▸ range_nonempty (fun ω => addressPrefix c ω N)

/-- Exhaustive finite inverse compositions approximate the entire actual Julia
set at a certified geometric rate. -/
theorem hausdorffDist_finiteJuliaApprox_le {c : ℂ} (hc : c ∈ parameterPatch) (N : ℕ) :
    Metric.hausdorffDist (finiteJuliaApprox c N : Set ℂ) (julia c) ≤
      6 * (3 / 4 : ℝ) ^ N := by
  rw [finiteJuliaApprox_eq_range, ← range_addressPoint_julia hc]
  refine Metric.hausdorffDist_le_of_mem_dist (by positivity) ?_ ?_
  case refine_2 =>
    exact fun _ ⟨ω, hω⟩ => ⟨addressPrefix c ω N, mem_range_self ω,
      by simpa only [hω, dist_comm] using addressPrefix_error hc ω N⟩
  case refine_1 =>
    exact fun _ ⟨ω, hω⟩ => ⟨addressPoint c ω, mem_range_self ω,
      by simpa only [hω] using addressPrefix_error hc ω N⟩

theorem hausdorffEdist_finiteJuliaApprox_ne_top {c : ℂ}
    (hc : c ∈ parameterPatch) (N : ℕ) :
    EMetric.hausdorffEdist (finiteJuliaApprox c N : Set ℂ) (julia c) ≠ ⊤ := by
  exact Metric.hausdorffEdist_ne_top_of_nonempty_of_bounded
    (finiteJuliaApprox_nonempty c N) (nonempty_julia hc)
    (finiteJuliaApprox c N).finite_toSet.isCompact.isBounded (isCompact_julia hc).isBounded

/-- The exhaustive finite cloud gives a uniform error certificate for every
pixel of the explicit distance-field renderer. -/
theorem distanceImage_finiteJuliaApprox_grid_error
    {ι F : Type*} [Fintype ι] [PseudoMetricSpace F] (sample : ι → ℂ)
    {c : ℂ} (hc : c ∈ parameterPatch) (N : ℕ)
    {ψ : ℝ → F} {K : ℝ≥0} (hψ : LipschitzWith K ψ)
    {r : ℝ} (hr : 0 < r) :
    dist (fun i => distanceImage ψ r (finiteJuliaApprox c N : Set ℂ) (sample i))
      (fun i => distanceImage ψ r (julia c) (sample i)) ≤
        (6 * K / r) * (3 / 4 : ℝ) ^ N := by
  refine (distanceImage_grid_dist_le_hausdorffDist sample
    (hausdorffEdist_finiteJuliaApprox_ne_top hc N) hψ hr).trans ?_
  calc
    _ ≤ ((K : ℝ) / r) * (6 * (3 / 4 : ℝ) ^ N) :=
      mul_le_mul_of_nonneg_left (hausdorffDist_finiteJuliaApprox_le hc N) (div_nonneg K.2 hr.le)
    _ = (6 * K / r) * (3 / 4 : ℝ) ^ N := by ring

end FractalSync.JuliaCantorMorphology
