//! Bake authored Lateralus cues against the studio recording.
use num_complex::Complex64 as C;
use runtime_core::choreography_solo1::{solo_seed_decomposition,solo_seed_with_gains,SoloSeedGains};
use runtime_core::choreography_verse2::{lobe_decomposition, lobe_extent, Verse2RoutingSource};
use runtime_core::{
    direct_steering::SteeringPath, manifold::ManifoldConfig, model_io::fixed_point_effect_headings,
};
use serde_json::{json, Value};
use std::cell::Cell;

const CUES: [(f64, &str); 24] = [
    (0., "Intro"),
    (72.21, "Instrumental chorus"),
    (98.85, "Verse 1"),
    (124.04, "Pre-chorus 1"),
    (152.66, "Chorus 1"),
    (168.97, "Post-chorus 1"),
    (178.68, "Verse 2"),
    (203.55, "Pre-chorus 2"),
    (231.02, "Chorus 2"),
    (247.93, "Guitar solo 1"),
    (271.71, "Post-chorus 2"),
    (289., "Quiet polymetric bridge"),
    (297., "Bridge hi-hats"),
    (305., "Bridge guitar"),
    (322., "Bridge vocals"),
    (338., "Bridge kick and snare"),
    (372., "Swing on the spiral"),
    (399., "Human - whoosh"),
    (401.12, "Solo approach"),
    (405.30, "Guitar solo 2"),
    (439., "Finale guitar entrance"),
    (499.68, "Spiral out"),
    (517.05, "Pinch harmonics"),
    (531., "Held chords"),
];

const FIRST_PRE_CHORUS_RELEASE: f64 = 137.0;
const SECOND_PRE_CHORUS_RELEASE: f64 = 217.0;
// First sharp low-band attack at the entrance, on the rehearsal's 60 Hz clock.
const BRIDGE_KICK_ENTRANCE: f64 = 20_327. / 60.;
const BRIDGE_KICK_SEED: f64 = -1.425922026;
const BRIDGE_KICK_ARRIVAL: f64 = 338.;
const FINALE_VOCAL_START: f64 = 449.97;
const FINALE_TURN_START: f64 = 483.21;
const FINALE_TURN_ZOOM: f64 = 4.2;
const FINALE_SPIRAL_PREVIEW: f64 = 494.;
const FINALE_SPIRAL_DEPTH: f64 = 3000.;
const FINALE_SPIRAL_REVEAL_ZOOM: f64 = 16.;
// Restore 40% of the falloff from the previous inverse-zoom limit.
const SPIRAL_DEPTH_FALLOFF: f64 = 0.55 + 0.4 * (1.0 - 0.55);

#[derive(Clone, Copy)]
struct View {
    seed: C,
    center: C,
    zoom: f64,
    hue: f64,
    sat: f64,
    bright: f64,
    palette: u8,
    rotation: f64,
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0., 1.);
    x * x * x * (10. + x * (-15. + 6. * x))
}

// The multiplier disk parametrizes the connected main cardioid.
fn smooth_jerk(x: f64) -> f64 {
    let x = x.clamp(0., 1.);
    x.powi(4) * (35. + x * (-84. + x * (70. - 20. * x)))
}

fn cardioid_seed(multiplier: C) -> C {
    multiplier / 2. - multiplier * multiplier / 4.
}

fn round_frame(t: f64) -> usize {
    (60. * t).round() as usize
}

fn coordinates(row: &Value) -> C {
    C::new(row[0].as_f64().unwrap(), row[1].as_f64().unwrap())
}

// Stay on the exterior after the tightly cropped chorus entrance.
fn chorus_two_seed(age: f64, low: f64) -> C {
    let angle = 2.82 + 0.105 * (age * 0.22).sin() + 0.012 * (age * 1.55).sin();
    let radius = 1.034 + 0.012 * (low / 1.5).clamp(0., 1.);
    cardioid_seed(C::from_polar(radius, angle))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [band_path, finale_path, phrase_path, geodesic_path, output, options @ ..] =
        args.as_slice()
    else {
        return Err(
            "expected bands, finale, phrase boundaries, geodesics, and output paths".into(),
        );
    };
    let verse2_routing = match options {
        [] => Verse2RoutingSource::default(),
        [path] => serde_json::from_slice::<Verse2RoutingSource>(&std::fs::read(path)?)?,
        _ => return Err("expected at most one Verse 2 routing settings file".into()),
    };
    verse2_routing.validate()?;
    // Offline evidence modes retain the actual combined lobe direction, then
    // expose one component through the same authored transitions.
    let solo1_trace_mode = std::env::var("FRACTALSYNC_SOLO1_TRACE").unwrap_or_default();
    if !matches!(
        solo1_trace_mode.as_str(),
        "" | "base" | "cyan" | "magenta" | "radial"
    ) {
        return Err("invalid Guitar solo 1 trace mode".into());
    }
    let trace_mode = std::env::var("FRACTALSYNC_VERSE2_TRACE").unwrap_or_default();
    if !matches!(trace_mode.as_str(), "" | "base" | "cyan" | "magenta") {
        return Err("invalid Verse 2 trace mode".into());
    }

    // Offline inspection: additive wind terms only. Unset for rehearsal output.
    let wind_trace_mode = std::env::var("FRACTALSYNC_WIND_TRACE").unwrap_or_default();
    if !matches!(wind_trace_mode.as_str(), "" | "saw" | "shore" | "cyan" | "magenta" | "settle") {
        return Err("invalid wind trace mode".into());
    }
    let pinch_trace_mode = std::env::var("FRACTALSYNC_PINCH_TRACE").unwrap_or_default();
    if !matches!(pinch_trace_mode.as_str(), "" | "anchor" | "drift" | "high" | "cyan" | "magenta" | "exit") {
        return Err("invalid pinch trace mode".into());
    }
    // Offline counterfactuals retain non-lobe routing for attribution checks.
    let verse1_trace_mode = std::env::var("FRACTALSYNC_VERSE1_TRACE").unwrap_or_default();
    let verse1_cyan_gain = std::env::var("FRACTALSYNC_VERSE1_CYAN_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(0.48);
    let saturation_base = std::env::var("FRACTALSYNC_SATURATION_BASE").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(0.78);
    let saturation_probe_curve = std::env::var("FRACTALSYNC_SATURATION_PROBE_CURVE").ok().is_some_and(|x| x=="1");
    if !saturation_base.is_finite() { return Err("invalid saturation baseline".into()); }
    if !verse1_cyan_gain.is_finite() { return Err("invalid Verse 1 cyan gain".into()); }
    let verse1_cyan_frozen_gain = std::env::var("FRACTALSYNC_VERSE1_CYAN_FROZEN_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(verse1_cyan_gain);
    if !verse1_cyan_frozen_gain.is_finite() { return Err("invalid frozen Verse 1 cyan gain".into()); }
    let verse1_cyan_probe_curve = std::env::var("FRACTALSYNC_VERSE1_CYAN_PROBE_CURVE").ok().as_deref()==Some("1");
    let verse1_magenta_gain = std::env::var("FRACTALSYNC_VERSE1_MAGENTA_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(0.14);
    if !verse1_magenta_gain.is_finite() { return Err("invalid Verse 1 magenta gain".into()); }
    let verse1_magenta_frozen_gain = std::env::var("FRACTALSYNC_VERSE1_MAGENTA_FROZEN_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(verse1_magenta_gain);
    if !verse1_magenta_frozen_gain.is_finite() { return Err("invalid frozen Verse 1 magenta gain".into()); }
    let verse1_magenta_probe_curve = std::env::var("FRACTALSYNC_VERSE1_MAGENTA_PROBE_CURVE").ok().as_deref()==Some("1");
    let verse1_wander_gain = std::env::var("FRACTALSYNC_VERSE1_WANDER_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(0.38);
    if !verse1_wander_gain.is_finite() { return Err("invalid Verse 1 wander gain".into()); }
    let verse1_wander_frozen_gain = std::env::var("FRACTALSYNC_VERSE1_WANDER_FROZEN_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(verse1_wander_gain);
    if !verse1_wander_frozen_gain.is_finite() { return Err("invalid frozen Verse 1 wander gain".into()); }
    let verse1_wander_probe_curve = std::env::var("FRACTALSYNC_VERSE1_WANDER_PROBE_CURVE").ok().as_deref()==Some("1");
    let verse1_articulation_gain = std::env::var("FRACTALSYNC_VERSE1_ARTICULATION_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(0.8);
    if !verse1_articulation_gain.is_finite() { return Err("invalid Verse 1 articulation gain".into()); }
    let verse1_articulation_frozen_gain = std::env::var("FRACTALSYNC_VERSE1_ARTICULATION_FROZEN_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(verse1_articulation_gain);
    if !verse1_articulation_frozen_gain.is_finite() { return Err("invalid frozen Verse 1 articulation gain".into()); }
    let verse1_articulation_probe_curve = std::env::var("FRACTALSYNC_VERSE1_ARTICULATION_PROBE_CURVE").ok().as_deref()==Some("1");
    let verse_rest_gain = std::env::var("FRACTALSYNC_VERSE_REST_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(0.06);
    if !verse_rest_gain.is_finite() { return Err("invalid Verse rest gain".into()); }
    let verse_rest_frozen_gain = std::env::var("FRACTALSYNC_VERSE_REST_FROZEN_GAIN").ok().map(|x| x.parse::<f64>()).transpose()?.unwrap_or(verse_rest_gain);
    if !verse_rest_frozen_gain.is_finite() { return Err("invalid frozen Verse rest gain".into()); }
    let verse_rest_probe_curve = std::env::var("FRACTALSYNC_VERSE_REST_PROBE_CURVE").ok().as_deref()==Some("1");
    let solo1_gain=|name:&str|->Result<f64,Box<dyn std::error::Error>>{let x=std::env::var(name).ok().map(|v|v.parse::<f64>()).transpose()?.unwrap_or(1.0);if !x.is_finite(){return Err("invalid Solo 1 source gain".into())}Ok(x)};
    let solo1_scales=[solo1_gain("FRACTALSYNC_SOLO1_CYAN_SCALE")?,solo1_gain("FRACTALSYNC_SOLO1_MAGENTA_SCALE")?,solo1_gain("FRACTALSYNC_SOLO1_RADIAL_SCALE")?];
    let solo2_scales=[solo1_gain("FRACTALSYNC_SOLO2_CYAN_SCALE")?,solo1_gain("FRACTALSYNC_SOLO2_MAGENTA_SCALE")?,solo1_gain("FRACTALSYNC_SOLO2_RADIAL_SCALE")?];
    let solo2_frozen_scales=[std::env::var("FRACTALSYNC_SOLO2_CYAN_FROZEN").ok().map(|x|x.parse::<f64>()).transpose()?.unwrap_or(solo2_scales[0]),std::env::var("FRACTALSYNC_SOLO2_MAGENTA_FROZEN").ok().map(|x|x.parse::<f64>()).transpose()?.unwrap_or(solo2_scales[1]),std::env::var("FRACTALSYNC_SOLO2_RADIAL_FROZEN").ok().map(|x|x.parse::<f64>()).transpose()?.unwrap_or(solo2_scales[2])];
    if solo2_frozen_scales.iter().any(|x|!x.is_finite()){return Err("invalid frozen Solo 2 source gain".into())}
    let solo2_probe_curve=std::env::var("FRACTALSYNC_SOLO2_PROBE_CURVE").ok().as_deref()==Some("1");
    let solo1_frozen_scales=[std::env::var("FRACTALSYNC_SOLO1_CYAN_FROZEN").ok().map(|x|x.parse::<f64>()).transpose()?.unwrap_or(solo1_scales[0]),std::env::var("FRACTALSYNC_SOLO1_MAGENTA_FROZEN").ok().map(|x|x.parse::<f64>()).transpose()?.unwrap_or(solo1_scales[1]),std::env::var("FRACTALSYNC_SOLO1_RADIAL_FROZEN").ok().map(|x|x.parse::<f64>()).transpose()?.unwrap_or(solo1_scales[2])];
    if solo1_frozen_scales.iter().any(|x|!x.is_finite()){return Err("invalid frozen Solo 1 source gain".into())}
    let solo1_probe_curve=std::env::var("FRACTALSYNC_SOLO1_PROBE_CURVE").ok().as_deref()==Some("1");
    if !matches!(verse1_trace_mode.as_str(), "" | "base" | "cyan" | "magenta" | "articulation") {
        return Err("invalid Verse 1 trace mode".into());
    }
    // Counterfactuals for intro and chorus inspection; default remains unchanged.
    let opening_trace_mode = std::env::var("FRACTALSYNC_OPENING_TRACE").unwrap_or_default();
    if !matches!(opening_trace_mode.as_str(), "" | "base" | "radial" | "cyan" | "cymbal") {
        return Err("invalid opening trace mode".into());
    }
    let opening_enabled = |source: &str| opening_trace_mode.is_empty() || opening_trace_mode == source;
    let bridge_trace_mode = std::env::var("FRACTALSYNC_BRIDGE_TRACE").unwrap_or_default();
    if !matches!(bridge_trace_mode.as_str(), "" | "anchor" | "pulse" | "low" | "thump") {
        return Err("invalid bridge trace mode".into());
    }
    let swing_trace_mode = std::env::var("FRACTALSYNC_SWING_TRACE").unwrap_or_default();
    if !matches!(swing_trace_mode.as_str(), "" | "anchor" | "cyan" | "cartesian") {
        return Err("invalid swing trace mode".into());
    }
    let solo2_trace_mode = std::env::var("FRACTALSYNC_SOLO2_TRACE").unwrap_or_default();
    if !matches!(solo2_trace_mode.as_str(), "" | "base" | "cyan" | "magenta" | "radial") {
        return Err("invalid Guitar solo 2 trace mode".into());
    }
    let post1_trace_base = std::env::var("FRACTALSYNC_POST1_TRACE").unwrap_or_default();
    if !matches!(post1_trace_base.as_str(), "" | "base") {
        return Err("invalid post-chorus 1 trace mode".into());
    }
    let detail_trace_mode = std::env::var("FRACTALSYNC_DETAIL_TRACE").unwrap_or_default();
    if !matches!(detail_trace_mode.as_str(), "" | "base" | "bass" | "rest" | "articulation") {
        return Err("invalid verse detail trace mode".into());
    }
    let post2_trace_mode = std::env::var("FRACTALSYNC_POST2_TRACE").unwrap_or_default();
    if !matches!(post2_trace_mode.as_str(), "" | "base" | "cyan" | "magenta" | "radial" | "low") {
        return Err("invalid post-chorus 2 trace mode".into());
    }
    let pitstop_trace_mode = std::env::var("FRACTALSYNC_PITSTOP_TRACE").unwrap_or_default();
    if !matches!(pitstop_trace_mode.as_str(), "" | "base" | "cyan" | "magenta" | "radial") {
        return Err("invalid pitstop trace mode".into());
    }
    let human_trace_mode = std::env::var("FRACTALSYNC_HUMAN_TRACE").unwrap_or_default();
    if !matches!(human_trace_mode.as_str(), "" | "base" | "low" | "high") {
        return Err("invalid Human trace mode".into());
    }
    let human_enabled = |source: &str| human_trace_mode.is_empty() || human_trace_mode == source;
    let finale: Value = serde_json::from_slice(&std::fs::read(finale_path)?)?;
    let saw = finale["finale"]["frames"]
        .as_array()
        .ok_or("missing sawtooth rehearsal")?;
    let cycle = finale["finale"]["cycle_seconds"]
        .as_f64()
        .ok_or("missing cycle duration")?;
    let phrases: Vec<Value> = serde_json::from_slice(&std::fs::read(phrase_path)?)?;
    let spiral = C::new(-0.745, 0.113);
    // A negative real exit keeps the two dust clusters mirror-symmetric.
    let exit_seed = C::new(-10., 0.);
    // For large |c|, the two main dust clusters lie near ±sqrt(-c).
    let vertical_dust_roll = std::f64::consts::FRAC_PI_2 - (-exit_seed).arg() / 2.;
    let first_spiral = C::new(-0.745, -0.113);
    let first_center = C::new(-0.73254, -0.24301);
    let spiral_center = C::new(-0.73254, 0.24301);
    let [sx, sy, rx, ry] = fixed_point_effect_headings(spiral).ok_or("invalid spiral response")?;
    let (cyan, magenta) = (C::new(sx, sy), C::new(rx, ry));
    let verse_targets = [
        (1, C::new(0., 0.)),
        (2, C::new(-1., 0.)),
        (3, C::new(-0.12256116687665, 0.74486176661974)),
        (5, C::new(-0.50434017544624, 0.56276576145298)),
        (8, C::new(-0.35910239011245, 0.61735345339883)),
        (13, C::new(-0.40710408308510, 0.58485284286810)),
    ];
    let lobe_radius = |target: C| match target.re {
        x if x == 0. => 0.20,
        x if x == -1. => 0.105,
        x if x > -0.15 => 0.003,
        x if x < -0.49 => 0.0008,
        x if x > -0.39 => 0.0004,
        _ => 0.00008,
    };
    let turn_extents = verse_targets.map(|(period, target)| {
        let [_, _, rx, ry] = fixed_point_effect_headings(target)
            .unwrap_or([cyan.re, cyan.im, magenta.re, magenta.im]);
        lobe_extent(target, period, C::new(rx, ry), lobe_radius(target) / 8.)
    });
    let verse = phrases
        .iter()
        .filter_map(|row| {
            if row["track"] != "studio" {
                return None;
            }
            let period = row["syllables"].as_u64()?;
            let seed = verse_targets.iter().find(|p| p.0 == period)?.1;
            let onset = row["start_seconds"].as_f64()?;
            // Use the supplied line onset for the first two "All I see" cues.
            let onset = if period == 3 && (100.7..101.4).contains(&onset) {
                101.00
            } else if period == 3 && (180.1..180.7).contains(&onset) {
                180.37
            } else {
                onset
            };
            let duration = row["end_seconds"].as_f64()? - row["start_seconds"].as_f64()?;
            Some((onset, seed, duration))
        })
        .collect::<Vec<_>>();
    let onset_overrides: Vec<[f64; 2]> = std::fs::read_to_string(
        std::path::Path::new(phrase_path).with_file_name("studio-vocal-onsets.json"),
    )
    .ok()
    .map(|data| serde_json::from_str(&data))
    .transpose()?
    .unwrap_or_default();
    let mut verse = verse;
    for (onset, _, _) in &mut verse {
        if let Some([_, corrected]) = onset_overrides
            .iter()
            .find(|[original, _]| (*original - *onset).abs() < 0.001)
        {
            *onset = *corrected;
        }
    }
    verse.sort_by(|a, b| a.0.total_cmp(&b.0));
    // End of the vocal tail, checked on the isolated studio stem. The next
    // lyric onset remains the authority for arrival, including cue overrides.
    let verse_rest_ends_of_vocals = [111.90, 191.70, 203.45];
    let verse_rests = verse_rest_ends_of_vocals.map(|start| {
        (
            verse.partition_point(|(onset, _, _)| *onset <= start),
            start,
        )
    });
    let geodesics: Vec<Value> = serde_json::from_slice(&std::fs::read(geodesic_path)?)?;
    let config = ManifoldConfig::default();
    let mut routes = Vec::new();
    let mut verse_transfers = Vec::new();
    for (i, pair) in verse.windows(2).enumerate() {
        let (onset, from, duration) = pair[0];
        let (next_onset, to, _) = pair[1];
        if from == to
            || !((CUES[2].0..FIRST_PRE_CHORUS_RELEASE).contains(&onset)
                && next_onset < FIRST_PRE_CHORUS_RELEASE
                || (CUES[6].0..SECOND_PRE_CHORUS_RELEASE).contains(&onset)
                    && next_onset < SECOND_PRE_CHORUS_RELEASE)
            || verse_rests.iter().any(|(arrival, _)| *arrival == i + 1)
        {
            continue;
        }
        let departure = match (next_onset * 100.).round() as u32 {
            10866 => 108.40,
            18840 => 188.10,
            12979 => 129.56,
            13355 => 133.25,
            13575 => 135.43,
            20940 => 209.29,
            21306 => 212.39,
            21534 => 215.0,
            10350 => 102.95,
            18320 => 182.65,
            18157 => 180.75,
            _ => (onset + duration).clamp(next_onset - 0.75, next_onset),
        };
        let padding = ((0.328 - (next_onset - departure)) / 2.).clamp(0., 0.10);
        let route = if let Some(index) = routes
            .iter()
            .position(|(a, b, _)| (*a == from && *b == to) || (*a == to && *b == from))
        {
            index
        } else {
            let points = geodesics
                .iter()
                .filter_map(|row| {
                    let points = row["points"].as_array()?;
                    let a = coordinates(points.first()?);
                    let b = coordinates(points.last()?);
                    ((a == from && b == to) || (a == to && b == from))
                        .then_some((row["route_metric_length"].as_f64()?, points))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .ok_or_else(|| format!("missing Map Surface route {from} to {to}"))?
                .1;
            let mut points: Vec<_> = points.iter().map(coordinates).collect();
            if points[0] != from {
                points.reverse();
            }
            let route = SteeringPath::plan_metric_course(&points, 600., &config)?;
            routes.push((from, to, route));
            routes.len() - 1
        };
        verse_transfers.push((i + 1, departure - padding, next_onset + padding, route));
    }
    let band_data = std::fs::read_to_string(band_path)?;
    let (levels, articulation): (Vec<_>, Vec<_>) = band_data
        .lines()
        .map(|line| {
            let values = line
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<f64>, _>>()?;
            match values.as_slice() {
                &[low, mid, high, hat, guitar] => Ok(([low, mid, high], (hat, guitar))),
                &[low, mid, high, hat] => Ok(([low, mid, high], (hat, mid))),
                &[low, mid, high] => Ok(([low, mid, high], (high, mid))),
                _ => Err("expected three RMS bands and an optional hi-hat band".into()),
            }
        })
        .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?
        .into_iter()
        .unzip();
    let mut slow = Vec::with_capacity(levels.len());
    let mut color = [0.; 3];
    let mut chorus_low = Vec::with_capacity(levels.len());
    let mut body = 0.0;
    let mut kick_zoom = 0.0_f64;
    let mut low_band_attack = Vec::with_capacity(levels.len());
    let mut bridge_rms = Vec::with_capacity(levels.len());
    let mut bridge_attack = 0.;
    let mut bridge_rms_smoothed = 0.;
    let mut hat_body = 0.0;
    let mut hat_pulse = 0.0_f64;
    let mut hi_hat_attack = Vec::with_capacity(levels.len());
    let mut guitar_body = 0.;
    let mut guitar_follow = 0.;
    let mut guitar_motion = Vec::with_capacity(levels.len());
    for (row, (hat, guitar)) in levels.iter().zip(articulation) {
        for i in 0..3 {
            color[i] += (row[i] - color[i]) * 0.018;
        }
        slow.push(color);
        body += (row[0] - body) * 0.09;
        chorus_low.push(body);
        // Follow the kick attack and let the camera settle over the next few frames.
        let attack = ((row[0] - body - 0.09) / 0.62).clamp(0., 1.);
        kick_zoom = attack.max(kick_zoom * 0.84);
        low_band_attack.push(kick_zoom);
        bridge_attack += (kick_zoom - bridge_attack) * 0.46;
        bridge_rms_smoothed += (bridge_attack - bridge_rms_smoothed) * 0.46;
        bridge_rms.push(bridge_rms_smoothed);
        // Lift the short cymbal attack above the bed, then let the highlight decay.
        hat_body += (hat - hat_body) * 0.09;
        let attack = ((hat - hat_body - 0.035) / 0.24).clamp(0., 1.);
        hat_pulse = attack.max(hat_pulse * 0.77);
        hi_hat_attack.push(hat_pulse);
        guitar_body += (guitar - guitar_body) * 0.065;
        let guitar_accent = ((guitar - guitar_body) * 1.8).clamp(0., 1.);
        let guitar_level = (0.62 * guitar + 0.52 * guitar_accent).clamp(0., 1.);
        guitar_follow += (guitar_level - guitar_follow) * 0.44;
        guitar_motion.push(guitar_follow);
    }
    let crash = (round_frame(73.0)..round_frame(75.0))
        .find(|&i| {
            levels[i][2] > 0.38 && levels[i][0] > 0.48 && levels[i][2] - levels[i - 3][2] > 0.12
        })
        .ok_or("first chorus crash not detected")?;
    let crash_time = crash as f64 / 60.;
    // Keep the crash as the cue, but lead into it with the guitar's mid-band swell.
    // The studio guitar stem starts its sustained rise near 73.15 s.
    let swell_start = crash_time - 0.62;
    let swell_frame = round_frame(swell_start);
    let swell_progress: Vec<_> = levels[swell_frame..crash]
        .iter()
        .scan(0.0, |sum, row| {
            *sum += 0.05 + row[1] * row[1];
            Some(*sum)
        })
        .collect();
    let swell_total = *swell_progress.last().ok_or("missing guitar swell")?;
    let mut cues = CUES;
    cues[15].0 = BRIDGE_KICK_ENTRANCE;
    cues[1].0 = crash as f64 / 60.;
    let fill = (round_frame(399.5)..round_frame(400.65))
        .max_by(|&a, &b| {
            let accent =
                |i: usize| levels[i][2] + levels[i][0] - levels[i - 4][2] - levels[i - 4][0];
            accent(a).total_cmp(&accent(b))
        })
        .unwrap() as f64
        / 60.;
    cues[18].0 = fill;
    cues[17].1 = "Human - held vocal";
    cues[18].1 = "Human - drum fill";
    let turn_to = |time: f64| {
        let age = (time - (FINALE_TURN_START - 2.)).max(0.);
        let vocal_turn =
            smooth((time - FINALE_VOCAL_START) / (FINALE_TURN_START - FINALE_VOCAL_START));
        1.5 * vocal_turn + 0.28 * age.powi(2) / (age + 0.5)
    };
    let spiral_start = cues[21].0;
    let pullback_start = spiral_start - 3.;
    let pullback_duration = cues[22].0 - pullback_start;
    let pullback_spin = 0.10;
    let pullback_rotation = |t: f64| {
        if t <= pullback_start {
            return turn_to(t);
        }
        let approach_age = pullback_start - (FINALE_TURN_START - 2.);
        let approach_spin = 0.28 * (1. - (0.5 / (approach_age + 0.5)).powi(2));
        let age = t - pullback_start;
        let slowdown_seconds = 3.;
        let u = (age / slowdown_seconds).min(1.);
        // Integrate the remaining share of the incoming angular speed.
        let slowdown = slowdown_seconds * (u - u.powi(3) + 0.5 * u.powi(4));
        turn_to(pullback_start) + pullback_spin * age + (approach_spin - pullback_spin) * slowdown
    };
    // The dark ring on the outer arm was located in the wider, fixed-seed render.
    let spiral_eye = C::new(-0.73730, 0.23969);
    let nested_eye = C::new(-0.73695348, 0.23992303);
    let nested_zoom = 13_500_f64;
    let nested_factor = nested_zoom / FINALE_SPIRAL_DEPTH;
    let period_two_point = |seed: C| -0.5 * (1. + (C::new(-3., 0.) - 4. * seed).sqrt());
    let eye_offset = spiral_eye - period_two_point(spiral);
    let spiral_camera = |t: f64, seed: C| {
        let approach =
            ((t - FINALE_TURN_START) / (FINALE_SPIRAL_PREVIEW - FINALE_TURN_START)).clamp(0., 1.);
        let early_dive = smooth(approach + 0.60 * approach * (1. - approach));
        let orbit_age = t - FINALE_SPIRAL_PREVIEW;
        let orbit_angle = -0.7 + 0.64 * orbit_age;
        let nested_pan = C::from_polar(0.000014, orbit_angle);
        let (center, zoom) = if t < pullback_start {
            let aim = smooth((t - FINALE_TURN_START) / 2.8);
            // Pass the eye on its outer side, then let it slide into the frame.
            let approach_eye = smooth((t - 486.40) / 2.22);
            let settle_eye = smooth((t - 488.60) / 2.45);
            let frame_eye = approach_eye * (1. + 0.24 * (1. - settle_eye));
            // Keep the boundary away from the edge of the frame during the initial pan.
            let edge_framing = C::new(-0.25, -0.09) * (4. * aim * (1. - aim));
            let look_at = (period_two_point(seed) + eye_offset * frame_eye) * aim + edge_framing;
            let pan = C::from_polar(0.00022 * smooth((orbit_age + 0.65) / 1.55), orbit_angle);
            let explore = smooth(orbit_age / 2.25);
            let center = look_at + pan;
            let zoom = FINALE_TURN_ZOOM * (FINALE_SPIRAL_DEPTH / FINALE_TURN_ZOOM).powf(early_dive);
            (
                center + (nested_eye + nested_pan - center) * explore,
                zoom * nested_factor.powf(explore),
            )
        } else {
            let age = t - pullback_start;
            let progress = (age / pullback_duration).clamp(0., 1.);
            let reveal = smooth(progress + 0.60 * progress * (1. - progress));
            let nested_reveal = smooth(age / 4.);
            let zoom = FINALE_SPIRAL_DEPTH
                * (FINALE_SPIRAL_REVEAL_ZOOM / FINALE_SPIRAL_DEPTH).powf(reveal)
                * nested_factor.powf(1. - nested_reveal);
            // Widen from the small eye to its hurricane, then to the parent spiral.
            let reframe_start_zoom = 2100_f64;
            let reframe_end_zoom = 33.;
            let reframe = smooth(
                (reframe_start_zoom / zoom).ln() / (reframe_start_zoom / reframe_end_zoom).ln(),
            );
            let pan = C::from_polar(0.00022 * (1. - smooth(age / 2.5)), orbit_angle);
            let center = spiral_eye + pan + (spiral_center - spiral_eye) * reframe;
            (
                nested_eye + nested_pan + (center - nested_eye - nested_pan) * nested_reveal,
                zoom,
            )
        };
        (center, zoom, pullback_rotation(t))
    };
    let playback_time = Cell::new(0.0_f64);
    let view = |section: usize, t: f64, [low, mid, high]: [f64; 3]| -> View {
        let verse1_cyan_gain=if verse1_cyan_probe_curve {0.24+0.24*(0.2*t).sin()} else if t!=playback_time.get(){verse1_cyan_frozen_gain}else{verse1_cyan_gain};
        let verse1_magenta_gain=if verse1_magenta_probe_curve {0.07+0.07*(0.2*t).sin()} else if t!=playback_time.get(){verse1_magenta_frozen_gain}else{verse1_magenta_gain};
        let verse1_wander_gain=if verse1_wander_probe_curve {0.19+0.19*(0.2*t).sin()} else if t!=playback_time.get(){verse1_wander_frozen_gain}else{verse1_wander_gain};
        let verse1_articulation_gain=if verse1_articulation_probe_curve {0.5+0.5*(0.2*t).sin()} else if t!=playback_time.get(){verse1_articulation_frozen_gain}else{verse1_articulation_gain};
        let verse_rest_gain=if verse_rest_probe_curve {0.03+0.03*(0.2*t).sin()} else if t!=playback_time.get(){verse_rest_frozen_gain}else{verse_rest_gain};
        let solo1_scales=if solo1_probe_curve {[1.0+0.5*(0.2*t).sin(),1.0+0.4*(0.17*t).sin(),1.0+0.3*(0.13*t).sin()]}else if t!=playback_time.get(){solo1_frozen_scales}else{solo1_scales};
        let solo2_scales=if solo2_probe_curve {[1.0+0.5*(0.2*t).sin(),1.0+0.4*(0.17*t).sin(),1.0+0.3*(0.13*t).sin()]}else if t!=playback_time.get(){solo2_frozen_scales}else{solo2_scales};
        let index = round_frame(t).min(slow.len() - 1);
        let color = slow[index];
        let muted_mid = color[1];
        let age = (t - cues[section].0).max(0.);
        let mut v = View {
            seed: spiral,
            center: C::default(),
            zoom: 1.35,
            hue: 0.58,
            sat: if saturation_probe_curve {0.75+0.1*(0.2*t).sin()} else {saturation_base},
            bright: 0.64,
            palette: 0,
            rotation: 0.,
        };
        match section {
            0 => {
                let real_axis_arrival = swell_start + 0.24;
                let brake = real_axis_arrival - 1.20;
                let u = ((age - brake) / 1.20).clamp(0., 1.);
                let orbital_time = if age < brake {
                    age
                } else {
                    brake + 1.20 * (u + u.powi(4) * (15. - 39. * u + 34. * u * u - 10. * u.powi(3)))
                };
                let angle = 1.06 + (std::f64::consts::PI - 1.06) * orbital_time / real_axis_arrival;
                let approach = smooth_jerk((age - (swell_start - 0.28)) / 0.52);
                let radius = 1.88 + if opening_enabled("radial") { 0.19 * (low / 1.5) } else { 0. };
                v.seed = if age >= real_axis_arrival {
                    C::new(-1.7, 0.)
                } else {
                    let clearance = 0.06
                        * smooth_jerk((age - swell_start + 2.2) / 1.0)
                        * (1. - smooth_jerk((age - swell_start + 0.12) / 0.36));
                    C::from_polar(radius + (1.7 - radius) * approach, angle) + C::new(0., clearance)
                };
                let opening = 1. - smooth(age / 30.);
                v.zoom = 0.72 + 0.10 * (1. - opening);
                v.bright = 0.55 + 0.16 * opening;
                v.hue = 0.54 + 0.09 * muted_mid;
            }
            1 | 4 | 8 => {
                // Aim across the Shore near the main cardioid / period-two join.
                let angle = 2.81 + 0.14 * (age * 0.22).sin();
                let multiplier = C::from_polar(1., angle);
                let shore = cardioid_seed(multiplier);
                let outward = (multiplier - multiplier * multiplier) / 2.;
                v.seed = shore
                    + outward / outward.norm()
                        * (0.105 * (if opening_enabled("radial") { chorus_low[index] } else { 0. } - 0.60) + 0.012 * (age * 1.55).sin());
                if opening_enabled("cyan") {
                    if let Some([sx, sy, _, _]) = fixed_point_effect_headings(v.seed) {
                        v.seed += C::new(sx, sy) * (0.034 * (low - 0.55));
                    }
                }
                if section == 4 {
                    v.seed += outward / outward.norm() * 0.0095;
                } else if section == 8 {
                    let lean = smooth((age - 0.47) / 0.33);
                    let chorus_input = if opening_enabled("radial") { chorus_low[index] } else { 0. };
                    v.seed += (chorus_two_seed(age, chorus_input) - v.seed) * lean;
                }
                v.hue = 0.02 + 0.13 * mid;
                v.bright = 0.65 + 0.18 * high;
                v.rotation = 0.18 * age;
                if section == 8 && age < 0.36 {
                    v.zoom *= 1. + 0.19 * (1. - smooth(age / 0.36));
                }
            }
            2 | 3 | 6 | 7 => {
                let motion = match section {
                    3 => (1.75 * hi_hat_attack[index]).min(1.),
                    7 => (0.90 * low / 1.5 + 0.25 * low_band_attack[index]).min(1.),
                    _ => 0.,
                } * verse1_articulation_gain
                    * smooth((cues[section + 1].0 - t) / 0.16);
                let index = verse.partition_point(|row| row.0 <= t);
                if index > 0 {
                    let (time, target, _) = verse[index - 1];
                    let in_lobe = |target: C| {
                        let radius = lobe_radius(target);
                        let [sx, sy, rx, ry] = fixed_point_effect_headings(target)
                            .unwrap_or([cyan.re, cyan.im, magenta.re, magenta.im]);
                        if section == 6 {
                            if let Some(&(period, _)) =
                                verse_targets.iter().find(|&&(_, seed)| seed == target)
                            {
                                let decomposition = lobe_decomposition(
                                    target,
                                    period,
                                    radius,
                                    [sx, sy, rx, ry],
                                    low,
                                    high,
                                    hi_hat_attack[index],
                                    verse2_routing.at(t),
                                );
                                return match trace_mode.as_str() {
                                    "base" => decomposition.authored,
                                    "cyan" => decomposition.authored + decomposition.cyan_request,
                                    "magenta" => {
                                        decomposition.authored + decomposition.magenta_request
                                    }
                                    _ => decomposition.final_seed,
                                };
                            }
                            return target;
                        }
                let wander = C::from_polar(verse1_wander_gain, t * 2.0 + 0.38 * (t * 0.80).sin());
                        let response = match verse1_trace_mode.as_str() {
                            "base" | "articulation" => wander,
                    "cyan" => wander + C::new(sx, sy) * (verse1_cyan_gain * low / 1.5),
                    "magenta" => wander + C::new(rx, ry) * (verse1_magenta_gain * high / 1.5),
                            _ => wander
                            + C::new(sx, sy) * (verse1_cyan_gain * low / 1.5)
                            + C::new(rx, ry) * (verse1_magenta_gain * high / 1.5),
                        };
                        let extent = verse_targets
                            .iter()
                            .position(|&(_, seed)| seed == target)
                            .map_or(radius, |i| turn_extents[i]);
                        let excursion = if matches!(verse1_trace_mode.as_str(), "" | "articulation") {
                            motion
                        } else {
                            0.
                        };
                        target
                            + response * radius * (1. - excursion)
                            + C::new(rx, ry) * (extent * excursion)
                    };
                    let from = if index > 1 {
                        verse[index - 2].1
                    } else {
                        target
                    };
                    let travel = smooth((t - time) / 0.11);
                    let origin = if section < 6 { 98.85 } else { 178.68 };
                    let eighth =
                        (0.5 + 0.5 * (std::f64::consts::TAU * (t - origin) / 0.328).cos()).powi(5);
                    let arrives_by_rest =
                        verse_rests.iter().any(|(arrival, _)| *arrival + 1 == index)
                            || verse_transfers
                                .iter()
                                .any(|(arrival, _, _, _)| *arrival + 1 == index);
                    v.seed = if arrives_by_rest {
                        in_lobe(target)
                    } else {
                        in_lobe(from) + (in_lobe(target) - in_lobe(from)) * travel
                    };
                    if let Some(&(_, start)) =
                        verse_rests.iter().find(|(arrival, _)| *arrival == index)
                    {
                        let (next_onset, next_target, _) = verse[index];
                        if t >= start {
                            let duration = next_onset - start;
                            let progress = smooth((t - start) / duration);
                        let amplitude = (verse_rest_gain * duration).min(0.65);
                            let bend = if matches!(detail_trace_mode.as_str(), "" | "rest") {
                                C::from_polar(amplitude, -1.15 + 0.16 * muted_mid)
                            } else {
                                C::new(0., 0.)
                            };
                            let current = in_lobe(target);
                            v.seed = current
                                + (in_lobe(next_target) - current) * progress
                                + bend * (4. * progress * (1. - progress));
                        }
                    }
                    if let Some(&(arrival, departure, end, route)) = verse_transfers
                        .iter()
                        .find(|(_, departure, end, _)| (*departure..=*end).contains(&t))
                    {
                        let from = verse[arrival - 1].1;
                        let to = verse[arrival].1;
                        let (route_start, _, path) = &routes[route];
                        let progress = (t - departure) / (end - departure);
                        let along = if *route_start == from {
                            progress
                        } else {
                            1. - progress
                        };
                        v.seed = path.sample(along * path.duration()).position
                            + (in_lobe(from) - from) * (1. - smooth(progress / 0.25))
                            + (in_lobe(to) - to) * smooth((progress - 0.75) / 0.25);
                    }
                    v.hue = 0.58 + 0.15 * muted_mid;
                    v.bright = 0.55 + 0.09 * color[0] + 0.18 * eighth;
                    let release = match section {
                        3 => Some(FIRST_PRE_CHORUS_RELEASE),
                        7 => Some(SECOND_PRE_CHORUS_RELEASE),
                        _ => None,
                    };
                    if let Some(release) = release.filter(|&release| t >= release) {
                        let release_age = t - release;
                        let rabbit_root = C::from_polar(1., std::f64::consts::TAU / 3.);
                        let root_seed = cardioid_seed(rabbit_root);
                        if release_age < 1.8 && section != 7 {
                            v.seed += (root_seed - v.seed) * smooth(release_age / 1.8);
                        } else {
                            let cruise = smooth((release_age - 1.8) / 10.);
                            let angle = rabbit_root.arg()
                                + 0.68 * cruise
                                + 0.16 * cruise * (release_age * 0.85).sin();
                            // Give the low-band response room inside the cardioid
                            // while transferring out of the last lyric bulb.
                            let early_room = if section == 7 {
                                0.06 * (1. - cruise)
                            } else {
                                0.
                            };
                            let multiplier = C::from_polar(1. - 0.21 * cruise - early_room, angle);
                            // The other fixed point has multiplier 2 - multiplier.
                            // Keep its argument fixed while increasing its inverse scale.
                            let repelling = C::new(2., 0.) - multiplier;
                            let bass = if matches!(detail_trace_mode.as_str(), "" | "bass") {
                                if section == 7 { chorus_low[index] } else { low }
                            } else { 0. };
                            let pulse = 0.50 * (1. - multiplier.norm()) * bass / 1.5;
                            let phrase_seed = cardioid_seed(
                                multiplier
                                    + repelling / repelling.norm()
                                        * C::new(pulse, 0.82 * (1. - multiplier.norm()) * if matches!(detail_trace_mode.as_str(), "" | "articulation") { motion } else { 0. }),
                            );
                            let handoff = if section == 7 {
                                smooth(release_age / 0.64)
                            } else {
                                1.
                            };
                            v.seed += (phrase_seed - v.seed) * handoff;
                        }
                    }
                    let phase = release.map_or(0., |start| {
                        0.27 * smooth_jerk((t - start) / (cues[section + 1].0 - start))
                    });
                    v.hue = 0.58 + 0.15 * muted_mid + phase;
                    let pulse = if matches!(section, 3 | 7) {
                        0.
                    } else {
                        0.18 * eighth
                    };
                    v.bright = 0.55 + 0.09 * color[0] + pulse;
                }
                if section == 2 || section == 6 {
                    let period_eight = verse_targets
                        .iter()
                        .find(|(period, _)| *period == 8)
                        .unwrap()
                        .1;
                    let red_has_started = verse[..index]
                        .iter()
                        .rev()
                        .take_while(|(onset, _, _)| *onset >= cues[section].0)
                        .any(|(_, target, _)| *target == period_eight);
                    let white = if section == 2 { 100.15 } else { 179.84 };
                    v.palette = if t < white {
                        1
                    } else if !red_has_started {
                        2
                    } else {
                        3
                    };
                }
            }
            5 | 10 => {
                let radius_audio = if (section == 5 && post1_trace_base == "base")
                    || (section == 10 && !matches!(post2_trace_mode.as_str(), "" | "low")) {
                    0.
                } else { 0.09 * low };
                v.seed = C::new(-1.0, 0.0) + C::from_polar(0.05 + radius_audio, age * 0.80);
                v.hue = (0.05 + 0.18 * age + 0.30 * muted_mid).fract();
                v.sat = 1.0;
                v.palette = 4;
                v.bright = 0.65 + 0.20 * low;
            }
            9 | 19 => {
                let four_bars = 4.0 * 3.0 * 0.705881;
                let anchor = spiral
                    + C::new(
                        0.008 * (age * 0.17).sin(),
                        0.010 + 0.007 * (age * 0.13).sin(),
                    );
                let rotation_phase = std::f64::consts::TAU * age / four_bars;
                let parts = if section==9 || section==19 {let gains=if section==9{solo1_scales}else{solo2_scales};solo_seed_with_gains(anchor,rotation_phase,low,high,cyan,magenta,SoloSeedGains{cyan:0.0014*gains[0],magenta:0.005*gains[1],radial:0.004*gains[2]})} else {
                    solo_seed_decomposition(anchor, rotation_phase, low, high, cyan, magenta)};
                v.seed = if section == 9 && (cues[9].0..cues[10].0).contains(&playback_time.get()) {
                    match solo1_trace_mode.as_str() {
                        "base" => parts.authored,
                        "cyan" => parts.authored + parts.cyan,
                        "magenta" => parts.authored + parts.magenta,
                        "radial" => parts.authored + parts.low_radial,
                        _ => parts.final_seed,
                    }
                } else if section == 9 && (cues[10].0..cues[10].0 + 0.7).contains(&playback_time.get()) && !post2_trace_mode.is_empty() {
                    match post2_trace_mode.as_str() {
                        "cyan" => parts.authored + parts.cyan,
                        "magenta" => parts.authored + parts.magenta,
                        "radial" => parts.authored + parts.low_radial,
                        _ => parts.authored,
                    }
                } else if section == 19 && (cues[19].0..cues[20].0 + 0.7).contains(&playback_time.get()) && !pitstop_trace_mode.is_empty() {
                    match pitstop_trace_mode.as_str() {
                        "base" => parts.authored,
                        "cyan" => parts.authored + parts.cyan,
                        "magenta" => parts.authored + parts.magenta,
                        "radial" => parts.authored + parts.low_radial,
                        _ => parts.final_seed,
                    }
                } else if section == 19 && (cues[19].0..cues[20].0).contains(&playback_time.get()) {
                    match solo2_trace_mode.as_str() {
                        "base" => parts.authored,
                        "cyan" => parts.authored + parts.cyan,
                        "magenta" => parts.authored + parts.magenta,
                        "radial" => parts.authored + parts.low_radial,
                        _ => parts.final_seed,
                    }
                } else {
                    parts.final_seed
                };
                v.zoom = if section == 19 { 3.7 } else { 3.4 };
                v.rotation = 0.20 * rotation_phase.sin() + age * 0.46;
                v.hue = 0.67 + 0.15 * muted_mid;
            }
            11..=15 => {
                let bridge_age = (t - cues[11].0).max(0.);
                // Slow the approach to the kick entrance.
                let route_age = if bridge_age < 50. {
                    bridge_age * 41. / 50.
                } else {
                    41. + (bridge_age - 50.) * (42. / 33.)
                };
                let anchor = C::new(-1.95 + 1.07 * smooth(route_age / 83.), 0.);
                let phase = bridge_age / (0.705881 * 0.5);
                let pulse =
                    |n: f64| (0.5 + 0.5 * (std::f64::consts::TAU * phase / n).cos()).powi(6);
                let hats = if section >= 12 { pulse(5.) } else { 0. };
                let kick = if section >= 15 {
                    0.045 * low
                } else {
                    0.005 * low
                };
                let kick_age = t - BRIDGE_KICK_ENTRANCE;
                let alignment = smooth_jerk((t - BRIDGE_KICK_ARRIVAL + 1.35) / 1.35)
                    * (1. - smooth_jerk((kick_age - 0.34) / 0.75));
                let bridge_seed = anchor.re + 0.004 * pulse(6.) + kick;
                let armed = smooth_jerk((kick_age + 0.22) / 0.17);
                let excess = bridge_rms[index] - 0.12;
                let thump = (0.365 * excess.max(0.) * smooth(excess / 0.035)).min(0.074) * armed;
                let thump_seed = BRIDGE_KICK_SEED + thump;
                v.seed = C::new(bridge_seed + (thump_seed - bridge_seed) * alignment, 0.);
                v.seed = match bridge_trace_mode.as_str() {
                    "anchor" => C::new(anchor.re * (1. - alignment) + BRIDGE_KICK_SEED * alignment, 0.),
                    "pulse" => C::new(0.004 * pulse(6.) * (1. - alignment), 0.),
                    "low" => C::new(kick * (1. - alignment), 0.),
                    "thump" => C::new(thump * alignment, 0.),
                    _ => v.seed,
                };
                v.zoom = 1.35 + 0.10 * hats;
                v.bright = 0.44 + 0.15 * hats + 0.14 * low;
                v.hue = 0.09 + 0.05 * muted_mid;
                v.sat = 0.83;
                v.bright *= 0.90;
            }
            16 => {
                v.zoom = 3.0 * (512_f64 / 3.0).powf(smooth(age / 27.));
                let depth_gain = (3.0 / v.zoom).powf(SPIRAL_DEPTH_FALLOFF);
                v.seed = first_spiral
                    + cyan.conj() * (0.0014 * low * depth_gain)
                    + (1. - smooth(age / 5.0)) * C::new(0.002 * low, 0.002 * high);
                v.seed = match swing_trace_mode.as_str() {
                    "anchor" => first_spiral,
                    "cyan" => cyan.conj() * (0.0014 * low * depth_gain),
                    "cartesian" => (1. - smooth(age / 5.0)) * C::new(0.002 * low, 0.002 * high),
                    _ => v.seed,
                };
                v.center = first_center * smooth((age - 0.35) / 3.2);
                v.rotation = -1.10 * smooth(age / 27.);
                v.hue = 0.69 + 0.07 * muted_mid;
            }
            17 | 18 => {
                let release = (t - cues[18].0).max(0.);
                let fill_length = (399. + 3. * 0.705881 - cues[18].0).max(0.55);
                let spread = smooth(release / fill_length);
                v.seed = first_spiral
                    + smooth(release / 0.18)
                        * C::new(
                            0.055 * (release * 13.).sin() + if human_enabled("low") { 0.018 * low } else { 0. },
                            -0.04 - 0.045 * (release * 9.).cos() - if human_enabled("high") { 0.013 * high } else { 0. },
                        );
                v.center = first_center * (1. - spread);
                v.zoom = 512_f64 * (2.0_f64 / 512.).powf(spread);
                v.rotation = -1.10 + 1.45 * spread;
                v.hue = 0.69 + 0.07 * muted_mid + 0.20 * high * smooth(release / 0.18);
            }
            20 => {
                // Phase trial from the low-frequency pitch scan. Retain the scored tempo.
                let position = ((age / cycle + 0.575) / 3.).fract() * 720.;
                let i = (position as usize).min(719);
                let a = coordinates(&saw[i]["seed"]);
                let b = coordinates(&saw[i + 1]["seed"]);
                // Remove the small three-cycle anchor drift at loop seams.
                let drift = coordinates(&saw[720]["seed"]) - coordinates(&saw[0]["seed"]);
                v.seed = a + (b - a) * (position - i as f64) - drift * (position / 720.);
                v.seed += drift * (age / 49.71).clamp(0., 1.);
                // Shift the existing palette around its cycle without changing its colors.
                let palette_phase = (age / (spiral_start - cues[section].0)).clamp(0., 1.);
                v.hue = 0.52 + palette_phase;
                let turn_lead = smooth((t - FINALE_TURN_START) / 2.8);
                let wind_age = (t - FINALE_TURN_START).max(0.);
                let wind = smooth(wind_age / 1.25);
                let route = smooth(wind_age / (cues[21].0 - FINALE_TURN_START));
                let angle = 0.78 + 2.22 * route + 0.24 * (muted_mid - color[2]);
                let shore = cardioid_seed(C::from_polar(1., angle));
                let saw_seed = v.seed;
                let mut wind_seed = shore;
                let mut cyan_part = C::new(0., 0.);
                let mut magenta_part = C::new(0., 0.);
                if let Some([sx, sy, tx, ty]) = fixed_point_effect_headings(shore) {
                    cyan_part = C::new(sx, sy) * (0.075 * (chorus_low[index] - 0.48));
                    magenta_part = C::new(tx, ty) * (0.068 * (color[2] - 0.4));
                    wind_seed += cyan_part + magenta_part;
                }
                v.seed += (wind_seed - v.seed) * wind;
                // Follow the boundary landmark as the wind gives way to the final seed.
                let settle = smooth((t - 483.55) / 5.35);
                let detour = 4. * settle * (1. - settle);
                v.seed += (spiral - v.seed) * settle + C::new(0., 0.42 * detour);
                v.seed = match wind_trace_mode.as_str() {
                    "saw" => saw_seed * (1. - wind) * (1. - settle),
                    "shore" => shore * wind * (1. - settle),
                    "cyan" => cyan_part * wind * (1. - settle),
                    "magenta" => magenta_part * wind * (1. - settle),
                    "settle" => spiral * settle + C::new(0., 0.42 * detour),
                    _ => v.seed,
                };
                let (center, zoom, rotation) = spiral_camera(t, v.seed);
                v.center = center;
                let vocal_push = smooth((t - FINALE_VOCAL_START) / 1.9);
                v.zoom += (2.8 - v.zoom) * vocal_push;
                let vocal_progress = ((t - FINALE_VOCAL_START)
                    / (FINALE_TURN_START - FINALE_VOCAL_START))
                    .clamp(0., 1.);
                let vocal_creep = 2.2_f64.powf(smooth(vocal_progress));
                v.zoom *= vocal_creep;
                // Begin the wind dive at the vocal zoom and taper the offset into the existing shot.
                let wind_offset = (2.8 * 2.2 - FINALE_TURN_ZOOM) * (1. - smooth(wind_age / 6.));
                v.zoom += (zoom + wind_offset - v.zoom) * turn_lead;
                v.rotation = rotation;
                v.bright += 0.15 + 0.10 * low;

                let pulse_gain = smooth(age / 0.45) * (1. - smooth(t - (FINALE_TURN_START - 1.)));
                let pulse = low_band_attack[index] * pulse_gain;
                v.zoom *= 1. + 0.32 * pulse;
                v.bright += 0.08 * pulse;
            }
            21 => {
                (v.center, v.zoom, v.rotation) = spiral_camera(t, spiral);
                v.seed = spiral;
                v.hue += 0.025 * mid;
            }
            22 => {
                let drift = C::new(0.007 * (age * 0.62).sin(), 0.008 * (age * 0.44).sin());
                v.seed = spiral + (drift + magenta * (0.003 * high)) * smooth(age / 2.);
                v.seed = match pinch_trace_mode.as_str() {
                    "anchor" => spiral,
                    "drift" => drift * smooth(age / 2.),
                    "high" => magenta * (0.003 * high) * smooth(age / 2.),
                    "cyan" | "magenta" | "exit" => C::new(0., 0.),
                    _ => v.seed,
                };
                let unwind = smooth(age / 2.4) * smooth(age / 0.7);
                v.rotation = (pullback_rotation(cues[22].0) + pullback_spin * age) * (1. - unwind);
                v.center = spiral_center * (1. - smooth(age / 2.0));
                v.zoom = FINALE_SPIRAL_REVEAL_ZOOM
                    * (11. / FINALE_SPIRAL_REVEAL_ZOOM).powf(smooth(age / 2.4));
                v.hue = 0.58 + 0.15 * mid * smooth(age / 2.);
            }
            _ => {
                v.seed = spiral
                    + C::new(0.005 * (age * 0.64).sin(), 0.009 * (age * 0.53).sin())
                    + cyan * (0.013 * low)
                    + magenta * (0.008 * (1. - low / 1.5));
                let remaining = (1. - (t - 533.) / 31.25).clamp(0., 1.);
                let outro_pullback = smooth(1. - remaining.powi(3));
                let fade_kick = 1. - smooth((t - 552.25) / 12.);
                let kick = 0.32 * low_band_attack[index] * fade_kick;
                v.zoom = 2.4 * (1.05_f64 / 2.4).powf(outro_pullback) * (1. + kick);
                v.bright = 0.48 + 0.31 * low;
                v.hue = 0.03 + 0.18 * low + 0.36 * mid;
                let fade = smooth((t - 557.0) / 7.1);
                let exit_progress = ((t - 546.) / 18.25).clamp(0., 1.);
                let exit_mix = exit_progress.powi(2) * (3. - 2. * exit_progress);
                v.seed += (exit_seed - v.seed) * exit_mix;
                v.seed = match pinch_trace_mode.as_str() {
                    "anchor" => spiral * (1. - exit_mix),
                    "drift" => C::new(0.005 * (age * 0.64).sin(), 0.009 * (age * 0.53).sin()) * (1. - exit_mix),
                    "cyan" => cyan * (0.013 * low) * (1. - exit_mix),
                    "magenta" => magenta * (0.008 * (1. - low / 1.5)) * (1. - exit_mix),
                    "exit" => exit_seed * exit_mix,
                    "high" => C::new(0., 0.),
                    _ => v.seed,
                };
                v.zoom *= (0.32_f64 / 1.05).powf(exit_mix);
                v.bright *= 1. - 0.55 * fade;
            }
        }
        if matches!(section, 6 | 7) {
            // Conjugation mirrors the bulb sequence and its transfers together.
            v.seed = v.seed.conj();
        }
        v
    };
    let opening_chorus_bar = 9. * 0.705881 / 2.;
    let mut frames = Vec::new();
    let mut previous_rotation = 0.0;
    let mut previous_zoom = 0.0;
    let mut rendered_rotation = 0.0;
    let mut closing_roll = None;
    let closing_roll_start = cues[23].0 - 4.;
    for (i, levels) in levels.into_iter().enumerate() {
        let t = i as f64 / 60.;
        playback_time.set(t);
        let section = cues.partition_point(|cue| cue.0 <= t) - 1;
        let mut v = view(section, t, levels);
        if section == 0 && t >= swell_start {
            let planned = view(1, crash_time, levels);
            let swell = smooth(swell_progress[i - swell_frame] / swell_total);
            let seed_swell =
                smooth_jerk((t - swell_start - 0.27) / (crash_time - swell_start - 0.27));
            v.seed += (planned.seed - v.seed) * seed_swell;
            v.hue += (planned.hue - v.hue) * swell;
            v.zoom += (planned.zoom - v.zoom) * swell;
            v.bright += (planned.bright - v.bright) * swell;
        } else if section > 0 {
            let transition = match section {
                1 => 0.0,
                11 | 17 | 18 => 0.05,
                16 | 21 => 1.1,
                _ => 0.7,
            };
            let mix = if transition == 0. {
                1.
            } else {
                smooth((t - cues[section].0) / transition)
            };
            if mix < 1. {
                let a = view(section - 1, cues[section].0 - 1e-7, levels);
                let seed_mix = if matches!(section, 16 | 21) {
                    smooth((t - cues[section].0 - 0.45) / 0.65)
                } else {
                    mix
                };
                if !matches!(section, 3 | 7 | 15 | 21) {
                    v.seed = a.seed + (v.seed - a.seed) * seed_mix;
                }
                if section != 21 {
                    v.center = a.center + (v.center - a.center) * mix;
                    v.zoom = a.zoom * (v.zoom / a.zoom).powf(mix);
                    if section != 22 {
                        v.rotation = a.rotation + (v.rotation - a.rotation) * mix;
                    }
                }
                let hue_delta = v.hue - a.hue;
                v.hue = a.hue
                    + if section == 21 {
                        (hue_delta - hue_delta.round()) * mix
                    } else {
                        hue_delta * mix
                    };
                v.bright = a.bright + (v.bright - a.bright) * mix;
                v.sat = a.sat + (v.sat - a.sat) * mix;
            }
        }
        let vocal_push_in = (FINALE_VOCAL_START..FINALE_VOCAL_START + 1.9).contains(&t);
        if vocal_push_in || (v.zoom >= 2.5 && previous_zoom >= 2.5) {
            let delta = (v.rotation - previous_rotation).clamp(-0.032, 0.032);
            let turn_gain = if vocal_push_in {
                1.
            } else {
                smooth((v.zoom - 2.5) / 0.25)
            };
            rendered_rotation += delta * turn_gain;
        }
        previous_rotation = v.rotation;
        previous_zoom = v.zoom;
        // Set the final dust axis upright while the camera can still turn.
        let rotation = if t >= closing_roll_start {
            let (from, target) = *closing_roll.get_or_insert_with(|| {
                let pi = std::f64::consts::PI;
                let turns = ((rendered_rotation - vertical_dust_roll) / pi).round();
                let target = vertical_dust_roll + turns * pi;
                (rendered_rotation, target)
            });
            let mix = smooth((t - closing_roll_start) / (cues[23].0 - closing_roll_start));
            from + (target - from) * mix
        } else {
            rendered_rotation
        };
        if section == 7 {
            let fade = smooth((t - cues[7].0) / 0.45) * smooth((cues[8].0 - t) / 0.45);
            v.zoom *= 1. + 0.21 * guitar_motion[i] * fade;
        }
        if matches!(section, 4 | 8) {
            let age = t - cues[section].0;
            // Leave room for Chorus 2's real-axis sweep before pushing outward.
            let start = if section == 8 { 0.39 } else { 0.04 };
            let gain = if section == 8 { 0.12 } else { 0.17 };
            let window = smooth((age - start) / 0.18)
                * (1. - smooth((age - (opening_chorus_bar - 0.55)) / 0.55));
            let cymbal = (0.63 * hi_hat_attack[i] + 0.61 * levels[2] - 0.16).clamp(0., 1.);
            let multiplier = C::from_polar(1., 2.81 + 0.14 * (age * 0.22).sin());
            let outward = (multiplier - multiplier * multiplier) / 2.;
            if opening_enabled("cymbal") {
                v.seed += outward / outward.norm() * (gain * cymbal * window);
            }
        }
        // Keep the kick zoom active through the entire chorus push-in.
        for entrance in [cues[4].0, cues[8].0] {
            let lead = smooth((t - entrance + 1.9) / 0.36);
            let release = 1. - smooth((t - entrance - opening_chorus_bar) / 0.35);
            v.zoom *= 1. + 0.24 * low_band_attack[i] * lead * release;
        }
        frames.push([
            v.seed.re,
            v.seed.im,
            v.center.re,
            v.center.im,
            v.zoom,
            v.hue,
            v.sat,
            v.bright,
            f64::from(v.palette),
            rotation,
        ]);
    }
    // Stage the camera push independently of the seed and camera roll. Each
    // chorus reaches its framing on the downbeat after its opening 9/8 bar.
    for (section, target_zoom) in [(1, 1.72), (4, 2.45), (8, 20.)] {
        let start = cues[section].0;
        let end = cues[section + 1].0;
        let first = (start * 60.).ceil() as usize;
        let last = ((end * 60.).ceil() as usize).min(frames.len());
        for (offset, frame) in frames[first.min(last)..last].iter_mut().enumerate() {
            let time = (first + offset) as f64 / 60.;
            let push = smooth((time - start) / opening_chorus_bar) * smooth((end - time) / 0.85);
            frame[4] *= (target_zoom / 1.35_f64).powf(push);
            if section == 8 {
                let follow = smooth((time - start - 0.55) / 1.5) * smooth((end - time) / 0.95);
                let seed = C::new(frame[0], frame[1]);
                // The left fixed point sits inside a denser wreath of dust.
                let framing = 0.5 * (1. - (C::new(1., 0.) - 4. * seed).sqrt());
                frame[2] += (framing.re - frame[2]) * follow;
                frame[3] += (framing.im - frame[3]) * follow;
            }
        }
    }
    // Follow the chorus landmark into the solo, then settle on the solo's
    // wider framing. One log-zoom move replaces the separate pullback and push-in.
    let solo = cues[9].0;
    let handoff_start = solo - 0.95;
    let handoff_end = solo + 2.15;
    for (i, frame) in frames.iter_mut().enumerate() {
        let t = i as f64 / 60.;
        if !(handoff_start..handoff_end).contains(&t) {
            continue;
        }
        let pullback = smooth_jerk((t - handoff_start) / 2.40);
        frame[4] = 20. * (3.4_f64 / 20.).powf(pullback);
        let seed = C::new(frame[0], frame[1]);
        let eye = 0.5 * (1. - (C::new(1., 0.) - 4. * seed).sqrt());
        let recenter = smooth_jerk((t - solo + 0.10) / 1.85);
        frame[2] = (1. - recenter) * eye.re;
        // Arc up past the edge while the seed crosses into the solo region.
        let lift =
            smooth_jerk((t - solo + 0.30) / 0.68) * (1. - smooth_jerk((t - solo - 0.48) / 0.78));
        frame[3] = (1. - recenter) * eye.im + 0.20 * lift;
        let roll = smooth_jerk((t - solo - 1.3) / 0.85);
        frame[9] *= roll;
    }
    // Soften the nested-eye zoom in log space, where equal changes read as equal magnification ratios.
    // Read from the original camera track so the symmetric kernel does not shift the cue.
    let zoom_track: Vec<_> = frames.iter().map(|frame| frame[4].ln()).collect();
    let weights = [1., 8., 28., 56., 70., 56., 28., 8., 1.];
    let first = round_frame(FINALE_VOCAL_START);
    let last = round_frame(spiral_start + 4.).min(frames.len().saturating_sub(44));
    for i in first..last {
        let time = i as f64 / 60.;
        let wind_mix = smooth((time - FINALE_VOCAL_START) / 1.5)
            * (1. - smooth(time - (FINALE_SPIRAL_PREVIEW - 0.5)));
        let spiral_mix = smooth(time - (FINALE_SPIRAL_PREVIEW - 0.5))
            * (1. - smooth(time - (spiral_start + 3.)));
        let filtered: f64 = weights
            .iter()
            .enumerate()
            .map(|(tap, weight)| weight * zoom_track[i + tap * 11 - 44])
            .sum::<f64>()
            / 256.;
        frames[i][4] *= ((filtered - zoom_track[i]) * (0.65 * wind_mix + spiral_mix)).exp();
    }
    let mut menu = cues.to_vec();
    menu.extend([
        (443., "Finale full-band entrance"),
        (FINALE_VOCAL_START, "With my feet upon the ground"),
        (FINALE_TURN_START, "Following our will and wind"),
        (FINALE_SPIRAL_PREVIEW, "Ride the spiral"),
        (FIRST_PRE_CHORUS_RELEASE, "Connected instrumental lead-in"),
        (SECOND_PRE_CHORUS_RELEASE, "Connected lead-in to chorus 2"),
    ]);
    menu.sort_by(|a, b| a.0.total_cmp(&b.0));
    std::fs::write(
        output,
        serde_json::to_vec(&json!({"fps":60,"cues":menu,"frames":frames}))?,
    )?;
    Ok(())
}
