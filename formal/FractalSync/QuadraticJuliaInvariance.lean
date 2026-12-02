import FractalSync.QuadraticJuliaSet
import FractalSync.ExteriorRulerBounds

/-!
# Forward invariance of the actual quadratic Julia set

Removing the first element of an orbit does not change boundedness.
Continuity of the polynomial then sends the frontier of its filled set
into itself. The real radial exclusion consequently holds at every orbit
point, supplying an actual dynamical expansion premise for motion series.
-/

namespace FractalSync.QuadraticJuliaSet

open Set
open FractalSync.ExteriorRulerBounds (orbitTail)

theorem quadratic_mem_filledJulia_iff (c z : ℂ) :
    quadratic c z ∈ filledJulia c ↔ z ∈ filledJulia c := by
  constructor
  · rintro ⟨B, hB⟩
    refine ⟨max ‖z‖ B, ?_⟩
    rintro _ ⟨n, rfl⟩
    cases n with
    | zero => exact le_max_left _ _
    | succ n =>
      exact (show ‖(quadratic c)^[n] (quadratic c z)‖ ≤ B from
        hB (mem_range_self n)).trans (le_max_right _ _)
  · rintro ⟨B, hB⟩
    exact ⟨B, fun _ ⟨n, hn⟩ => hn ▸ hB (mem_range_self (n + 1))⟩

theorem preimage_filledJulia (c : ℂ) :
    quadratic c ⁻¹' filledJulia c = filledJulia c := by
  exact Set.ext (fun z => quadratic_mem_filledJulia_iff c z)

/-- Continuity and invariance of the filled set imply forward invariance
of its actual frontier. No open-mapping theorem is required for this direction. -/
theorem quadratic_mem_julia {c z : ℂ} (hz : z ∈ julia c) :
    quadratic c z ∈ julia c := by
  have hc : Continuous (quadratic c) := (continuous_id.pow 2).add continuous_const
  exact hc.frontier_preimage_subset (filledJulia c)
    (by simpa only [preimage_filledJulia] using hz)

/-- The orbit representation used by the derivative-series module remains
inside the actual Julia set at every step. -/
theorem orbitTail_mem_julia {c z : ℂ} (hz : z ∈ julia c) (n : ℕ) :
    orbitTail c z n ∈ julia c := by
  induction n with
  | zero => exact hz
  | succ n ih => exact quadratic_mem_julia ih

/-- The radial exclusion is a uniform lower bound at every actual orbit
point on the real cusp arc, rather than a sampled-orbit assumption. -/
theorem radius_le_norm_orbitTail (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1)
    {z : ℂ} (hz : z ∈ julia (realParameter r : ℂ)) (n : ℕ) :
    r ≤ ‖orbitTail (realParameter r : ℂ) z n‖ := by
  exact radius_le_norm_of_mem_julia r hr hr1 (orbitTail_mem_julia hz n)

end FractalSync.QuadraticJuliaSet
