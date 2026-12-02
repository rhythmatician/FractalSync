import FractalSync.QuadraticJuliaSet

/-!
# Rational parameter and inverse-domain rectangles

The parameter patch is contained in the playable disk `‖c‖ < 2`. The spatial
rectangle is a closed, bounded, nonempty common domain for both inverse branches.
-/

namespace FractalSync.JuliaCantorRectangle

open Set

def parameterPatch : Set ℂ :=
  {c | 3 / 2 ≤ c.re ∧ c.re ≤ 13 / 8 ∧ |c.im| ≤ 1 / 8}

def inverseDomain : Set ℂ :=
  {z | |z.re| ≤ 1 ∧ |z.im| ≤ 7 / 4}

theorem norm_parameter_lt_two {c : ℂ} (hc : c ∈ parameterPatch) : ‖c‖ < 2 := by
  have h := Complex.norm_le_abs_re_add_abs_im c
  linarith [hc.2.1, hc.2.2,
    abs_of_nonneg (le_trans (by norm_num : (0 : ℝ) ≤ 3 / 2) hc.1)]

theorem isClosed_inverseDomain : IsClosed inverseDomain := by
  exact (isClosed_le Complex.continuous_re.abs continuous_const).inter
    (isClosed_le Complex.continuous_im.abs continuous_const)

theorem zero_mem_inverseDomain : (0 : ℂ) ∈ inverseDomain := by
  norm_num [inverseDomain]

theorem norm_le_three_of_mem_inverseDomain {z : ℂ} (hz : z ∈ inverseDomain) :
    ‖z‖ ≤ 3 := by
  linarith [Complex.norm_le_abs_re_add_abs_im z, hz.1, hz.2]

end FractalSync.JuliaCantorRectangle
