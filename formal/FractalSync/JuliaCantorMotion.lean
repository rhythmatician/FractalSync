import FractalSync.JuliaCantorCoding
import FractalSync.JuliaCantorFrontier

/-!
# A constructed quadratic conjugacy on the certified Cantor patch

Transport keeps the unique binary address of an actual Julia point fixed.
Both its existence and the onto, inverse, and conjugacy properties are proved
from the constructed coding. No motion-existence premise is supplied.
-/

namespace FractalSync.JuliaCantorMotion

open Set
open FractalSync.QuadraticJuliaSet
open FractalSync.JuliaCantorRectangle
open FractalSync.JuliaCantorCoding
open FractalSync.JuliaCantorFrontier

/-- Keep the source point's branch address fixed while changing the parameter. -/
noncomputable def motion (c d z : ℂ) : ℂ := addressPoint d (addressOf c z)

theorem motion_initial {c z : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ filledJulia c) : motion c c z = z := by
  exact addressPoint_addressOf hc hz

theorem motion_address {c : ℂ} (hc : c ∈ parameterPatch)
    (d : ℂ) (ω : ℕ → Bool) : motion c d (addressPoint c ω) = addressPoint d ω := by
  exact congrArg (addressPoint d) (addressOf_addressPoint hc ω)

theorem motion_mem_filledJulia {d : ℂ} (hd : d ∈ parameterPatch) (c z : ℂ) :
    motion c d z ∈ filledJulia d := by
  exact addressPoint_mem_filledJulia hd (addressOf c z)

theorem motion_comp {d : ℂ} (hd : d ∈ parameterPatch) (c e z : ℂ) :
    motion d e (motion c d z) = motion c e z := by
  exact motion_address hd e (addressOf c z)

theorem motion_inverse {c d z : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) (hz : z ∈ filledJulia c) :
    motion d c (motion c d z) = z := by
  exact (motion_comp hd c c z).trans (motion_initial hc hz)

theorem motion_injOn {c d : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) : Set.InjOn (motion c d) (filledJulia c) := by
  exact fun z hz w hw h => (motion_inverse hc hd hz).symm.trans
    ((congrArg (motion d c) h).trans (motion_inverse hc hd hw))

theorem motion_image_filledJulia {c d : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) : motion c d '' filledJulia c = filledJulia d := by
  exact Set.Subset.antisymm
    (Set.image_subset_iff.mpr (fun z _ => motion_mem_filledJulia hd c z))
    (fun z hz => ⟨motion d c z, motion_mem_filledJulia hc d z, motion_inverse hd hc hz⟩)

theorem motion_image_julia {c d : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) : motion c d '' julia c = julia d := by
  simpa only [julia_eq_filledJulia hc, julia_eq_filledJulia hd] using
    motion_image_filledJulia hc hd

theorem motion_conjugacy {c d z : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) (hz : z ∈ filledJulia c) :
    quadratic d (motion c d z) = motion c d (quadratic c z) := by
  rw [motion, addressPoint_shift hd, motion, addressOf_quadratic hc hz]

theorem motion_displacement {c d z : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) (hz : z ∈ filledJulia c) :
    dist z (motion c d z) ≤ 3 * dist c d := by
  simpa only [motion, addressPoint_addressOf hc hz] using
    addressPoint_dist_le hc hd (addressOf c z)

end FractalSync.JuliaCantorMotion
