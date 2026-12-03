//! Re-evaluate an individual Verse 2 lobe hold after its authored center moves.
//!
//! Coordinates use the generator's pre-conjugation chart. Transfer paths are
//! not lobe holds: compose their endpoint responses using the existing route
//! weights, and conjugate every component only after that composition.
use num_complex::Complex64;
use crate::choreography_verse2::{attracting_cycle, lobe_decomposition, LobeDecomposition, Verse2Routing};
use crate::model_io::fixed_point_effect_headings;

/// Recompute the local scale/turn headings and lobe ray limit for an edited
/// hold. The period is an explicit role, not inferred from a slot or a point.
/// The straight path to the edit is sampled to catch moves across bulbs.
/// This finite numerical check is not a global proof of bulb identity, and
/// samples close to a boundary can be rejected.
pub fn relocate_lobe_hold(
    original: Complex64,
    edited: Complex64,
    period: u64,
    radius: f64,
    original_headings: [f64; 4],
    low: f64,
    high: f64,
    hihat_attack: f64,
    routing: Verse2Routing,
) -> Result<LobeDecomposition, &'static str> {
    if period == 0 || !radius.is_finite() || radius <= 0.0
        || !original.re.is_finite() || !original.im.is_finite()
        || !edited.re.is_finite() || !edited.im.is_finite()
        || !low.is_finite() || !high.is_finite() || !hihat_attack.is_finite()
        || original_headings.iter().any(|v| !v.is_finite()) {
        return Err("invalid Verse 2 lobe relocation input");
    }
    routing.validate()?;
    let headings = if edited == original {
        // Preserve the original branch and its existing fallback exactly.
        original_headings
    } else {
        for i in 0..=32 {
            let probe = original + (edited - original) * (i as f64 / 32.);
            if attracting_cycle(probe, period, Complex64::new(0., 0.)).is_none() {
                return Err("edited hold cannot be connected to its selected lobe by the sampled path");
            }
        }
        fixed_point_effect_headings(edited).ok_or("edited hold has no valid scale/turn headings")?
    };
    Ok(lobe_decomposition(edited, period, radius, headings, low, high, hihat_attack, routing))
}
