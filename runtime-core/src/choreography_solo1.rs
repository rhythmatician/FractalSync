//! Recovered Guitar solo 1 seed contributions in the studio choreography.
use num_complex::Complex64 as C;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoloSeedDecomposition {
    pub authored: C,
    pub low_radial: C,
    pub cyan: C,
    pub magenta: C,
    pub final_seed: C,
}

/// Decompose the existing orbit without calling its radial term cyan.
/// `anchor` and `phase` come from the authored, slowly drifting trajectory.
pub fn solo_seed_decomposition(
    anchor: C,
    phase: f64,
    low: f64,
    high: f64,
    cyan: C,
    magenta: C,
) -> SoloSeedDecomposition {
    let authored_orbit = C::from_polar(0.006, phase);
    let full_orbit = C::from_polar(0.006 + 0.004 * low, phase);
    let cyan = cyan * (0.0014 * low);
    let magenta = magenta * (0.005 * high);
    SoloSeedDecomposition {
        authored: anchor + authored_orbit,
        low_radial: full_orbit - authored_orbit,
        cyan,
        magenta,
        // Preserve the original order for bit-identical generator output.
        final_seed: anchor + full_orbit + cyan + magenta,
    }
}
