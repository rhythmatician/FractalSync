//! Measure local gesture headroom from a settled anchor using bounded Physics.
use num_complex::Complex64;
use runtime_core::manifold::ManifoldConfig;
use runtime_core::model_io::player_location_observation;
use runtime_core::patchbay_tutorial::{
    anchor_headroom, audio_waypoint_reachable, multiscale_anchor_candidates, ANCHOR_EFFECT_RATES,
};
use serde::Serialize;
use std::{env, fs};

#[derive(Serialize)]
struct Anchor {
    origin: [f64; 2],
    location: [f64; 2],
    observation: [f64; 9],
    reachable: bool,
    excursion: [f64; 2],
    joint_excursion: f64,
    rotating_excursion: f64,
    probe_cap: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: patchbay_anchor_lesson OUTPUT_JSON [RE IM]...")?;
    let spacing = if let Some(value) = env::var_os("PATCHBAY_ANCHOR_SPACING") {
        let spacing = value
            .to_str()
            .ok_or("expected a numeric anchor spacing")?
            .parse::<f64>()?;
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err("expected a positive finite anchor spacing".into());
        }
        Some(spacing)
    } else {
        None
    };
    let coordinates = args
        .map(|value| value.parse::<f64>())
        .collect::<Result<Vec<_>, _>>()?;
    let (points, remainder) = coordinates.as_chunks::<2>();
    if !remainder.is_empty() || coordinates.iter().any(|value| !value.is_finite()) {
        return Err("expected finite origin coordinates in pairs".into());
    }
    let defaults = [[-0.7569, 0.1439]];
    let points = if points.is_empty() {
        &defaults[..]
    } else {
        points
    };
    let config = ManifoldConfig::default();
    let mut anchors = Vec::new();
    for &[re, im] in points {
        let origin = Complex64::new(re, im);
        for c in multiscale_anchor_candidates(origin, spacing) {
            let observation = player_location_observation(c, (0.0, 0.0), &config);
            let reachable = audio_waypoint_reachable(origin, [0.0; 2], c);
            let [scale, turn, joint_excursion, rotating_excursion] =
                std::array::from_fn(|effect| anchor_headroom(c, effect));
            anchors.push(Anchor {
                origin: [origin.re, origin.im],
                location: [c.re, c.im],
                observation,
                reachable,
                excursion: [scale, turn],
                joint_excursion,
                rotating_excursion,
                probe_cap: *ANCHOR_EFFECT_RATES.last().unwrap(),
            });
        }
    }
    fs::write(path, serde_json::to_vec_pretty(&anchors)?)?;
    Ok(())
}
