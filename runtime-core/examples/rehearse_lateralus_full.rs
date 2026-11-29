//! Bake authored Lateralus cues against the studio recording.
use num_complex::Complex64 as C;
use runtime_core::{
    direct_steering::SteeringPath, manifold::ManifoldConfig, model_io::fixed_point_effect_headings,
};
use serde_json::{json, Value};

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
const BRIDGE_KICK_SEED: f64 = -1.4262478877046854;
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
fn cardioid_seed(multiplier: C) -> C {
    multiplier / 2. - multiplier * multiplier / 4.
}

fn round_frame(t: f64) -> usize {
    (60. * t).round() as usize
}

fn coordinates(row: &Value) -> C {
    C::new(row[0].as_f64().unwrap(), row[1].as_f64().unwrap())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [band_path, finale_path, phrase_path, geodesic_path, output] = args.as_slice() else {
        return Err(
            "expected bands, finale, phrase boundaries, geodesics, and output paths".into(),
        );
    };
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
            10886 => 108.58,
            18861 => 188.32,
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
    let levels = std::fs::read_to_string(band_path)?
        .lines()
        .map(|line| -> Result<[f64; 3], Box<dyn std::error::Error>> {
            let values = line
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<f64>, _>>()?;
            Ok(values.try_into().map_err(|_| "expected three bands")?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut slow = Vec::with_capacity(levels.len());
    let mut color = [0.; 3];
    let mut chorus_low = Vec::with_capacity(levels.len());
    let mut body = 0.0;
    let mut kick_zoom = 0.0_f64;
    let mut low_band_attack = Vec::with_capacity(levels.len());
    for row in &levels {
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
    }
    let crash = (round_frame(73.0)..round_frame(75.0))
        .find(|&i| {
            levels[i][2] > 0.38 && levels[i][0] > 0.48 && levels[i][2] - levels[i - 3][2] > 0.12
        })
        .ok_or("first chorus crash not detected")?;
    let crash_time = crash as f64 / 60.;
    // Keep the crash as the cue, but lead into it with the guitar's mid-band swell.
    let swell_start = crash_time - 1.35;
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
        let age = (time - FINALE_TURN_START).max(0.);
        0.28 * age.powi(2) / (age + 0.5)
    };
    let spiral_start = cues[21].0;
    let pullback_start = spiral_start - 3.;
    let pullback_duration = cues[22].0 - pullback_start;
    let pullback_spin = 0.10;
    let pullback_rotation = |t: f64| {
        if t <= pullback_start {
            return turn_to(t);
        }
        let approach_age = pullback_start - FINALE_TURN_START;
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
    let view = |section: usize, t: f64, [low, mid, high]: [f64; 3]| -> View {
        let index = round_frame(t).min(slow.len() - 1);
        let color = slow[index];
        let muted_mid = color[1];
        let age = (t - cues[section].0).max(0.);
        let mut v = View {
            seed: spiral,
            center: C::default(),
            zoom: 1.35,
            hue: 0.58,
            sat: 0.78,
            bright: 0.64,
            palette: 0,
            rotation: 0.,
        };
        match section {
            0 => {
                v.seed = C::from_polar(1.88 + 0.07 * (low / 1.5), 0.12 + age * 0.028);
                v.bright = 0.43 + 0.20 * low;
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
                        * (0.105 * (chorus_low[index] - 0.60) + 0.012 * (age * 1.55).sin());
                if let Some([sx, sy, _, _]) = fixed_point_effect_headings(v.seed) {
                    v.seed += C::new(sx, sy) * (0.034 * (low - 0.55));
                }
                v.hue = 0.02 + 0.13 * mid;
                v.bright = 0.65 + 0.18 * high;
                v.rotation = 0.18 * age;
                if section == 8 && age < 0.36 {
                    v.zoom *= 1. + 0.19 * (1. - smooth(age / 0.36));
                }
            }
            2 | 3 | 6 | 7 => {
                let index = verse.partition_point(|row| row.0 <= t);
                if index > 0 {
                    let (time, target, _) = verse[index - 1];
                    let in_lobe = |target: C| {
                        let radius = match target.re {
                            x if x == 0. => 0.20,
                            x if x == -1. => 0.105,
                            x if x > -0.15 => 0.003,
                            x if x < -0.49 => 0.0008,
                            x if x > -0.39 => 0.0004,
                            _ => 0.00008,
                        };
                        let [sx, sy, rx, ry] = fixed_point_effect_headings(target)
                            .unwrap_or([cyan.re, cyan.im, magenta.re, magenta.im]);
                        let wander = C::from_polar(0.38, t * 2.0 + 0.38 * (t * 0.80).sin());
                        let response = wander
                            + C::new(sx, sy) * (0.48 * low / 1.5)
                            + C::new(rx, ry) * (0.14 * high / 1.5);
                        target + response * radius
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
                            let amplitude = (0.06 * duration).min(0.65);
                            let bend = C::from_polar(amplitude, -1.15 + 0.16 * muted_mid);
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
                        if release_age < 1.8 {
                            v.seed += (root_seed - v.seed) * smooth(release_age / 1.8);
                        } else {
                            let cruise = smooth((release_age - 1.8) / 10.);
                            let angle = rabbit_root.arg()
                                + 0.68 * cruise
                                + 0.16 * cruise * (release_age * 0.85).sin();
                            let multiplier = C::from_polar(1. - 0.21 * cruise, angle);
                            // The other fixed point has multiplier 2 - multiplier.
                            // Keep its argument fixed while increasing its inverse scale.
                            let repelling = C::new(2., 0.) - multiplier;
                            let bass = if section == 7 { chorus_low[index] } else { low };
                            let pulse = 0.65 * (1. - multiplier.norm()) * bass / 1.5;
                            v.seed =
                                cardioid_seed(multiplier + repelling / repelling.norm() * pulse);
                        }
                        v.hue = 0.76 + 0.05 * muted_mid;
                        v.sat = 0.52;
                        v.bright = 0.39 + 0.09 * low;
                    }
                    v.hue = 0.58 + 0.15 * muted_mid;
                    v.bright = 0.55 + 0.09 * color[0] + 0.18 * eighth;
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
                v.seed = C::new(-1.0, 0.0) + C::from_polar(0.05 + 0.09 * low, age * 0.80);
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
                v.seed = anchor
                    + C::from_polar(0.006 + 0.004 * low, rotation_phase)
                    + cyan * (0.0014 * low)
                    + magenta * (0.005 * high);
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
                let alignment = smooth((kick_age + 0.5) / 0.5) * (1. - smooth(kick_age / 0.6));
                let bridge_seed = anchor.re + 0.004 * pulse(6.) + kick;
                v.seed = C::new(
                    bridge_seed + (BRIDGE_KICK_SEED - bridge_seed) * alignment,
                    0.,
                );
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
                            0.055 * (release * 13.).sin() + 0.018 * low,
                            -0.04 - 0.045 * (release * 9.).cos() - 0.013 * high,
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
                let palette_phase =
                    ((t - FINALE_VOCAL_START) / (spiral_start - FINALE_VOCAL_START)).clamp(0., 1.);
                v.hue = 0.52 + palette_phase;
                let turn_lead = smooth((t - FINALE_TURN_START + 2.0) / 2.0);
                let wind_age = (t - FINALE_TURN_START).max(0.);
                let wind = smooth(wind_age / 1.25);
                let route = smooth(wind_age / (cues[21].0 - FINALE_TURN_START));
                let angle = 0.78 + 2.22 * route + 0.24 * (muted_mid - color[2]);
                let shore = cardioid_seed(C::from_polar(1., angle));
                let mut wind_seed = shore;
                if let Some([sx, sy, tx, ty]) = fixed_point_effect_headings(shore) {
                    wind_seed += C::new(sx, sy) * (0.075 * (chorus_low[index] - 0.48))
                        + C::new(tx, ty) * (0.068 * (color[2] - 0.4));
                }
                v.seed += (wind_seed - v.seed) * wind;
                // Follow the boundary landmark as the wind gives way to the final seed.
                let settle = smooth((t - 483.55) / 5.35);
                let detour = 4. * settle * (1. - settle);
                v.seed += (spiral - v.seed) * settle + C::new(0., 0.42 * detour);
                let (center, zoom, rotation) = spiral_camera(t, v.seed);
                v.center = center;
                v.zoom += (zoom - v.zoom) * turn_lead;
                v.rotation = rotation;
                v.bright += 0.15 * smooth((t - 443.) / 0.18);
                if t < 443. {
                    v.sat = 0.45;
                }
                v.bright += 0.10 * low;

                let pulse_gain = smooth((t - FINALE_VOCAL_START) / 0.45)
                    * (1. - smooth(t - (FINALE_TURN_START - 1.)));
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
    let mut frames = Vec::new();
    let mut previous_rotation = 0.0;
    let mut previous_zoom = 0.0;
    let mut rendered_rotation = 0.0;
    let mut closing_roll = None;
    let closing_roll_start = cues[23].0 - 4.;
    for (i, levels) in levels.into_iter().enumerate() {
        let t = i as f64 / 60.;
        let section = cues.partition_point(|cue| cue.0 <= t) - 1;
        let mut v = view(section, t, levels);
        if section == 0 && t >= swell_start {
            let planned = view(1, crash_time, levels);
            let swell = smooth(swell_progress[i - swell_frame] / swell_total);
            v.seed += (planned.seed - v.seed) * swell;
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
                if !matches!(section, 3 | 7 | 21) {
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
        if v.zoom >= 2.5 && previous_zoom >= 2.5 {
            let delta = (v.rotation - previous_rotation).clamp(-0.032, 0.032);
            rendered_rotation += delta * smooth((v.zoom - 2.5) / 0.25);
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
