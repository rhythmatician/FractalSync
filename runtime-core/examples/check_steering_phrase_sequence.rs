//! Replay the known phrase targets in chronological order.
use num_complex::Complex64;
use runtime_core::{
    direct_steering::{SteeringPath, SteeringState},
    manifold::ManifoldConfig,
};
use serde::{Deserialize, Serialize};
use std::{env, fs};

#[derive(Clone, Deserialize)]
struct Phrase {
    track: String,
    section: String,
    syllables: u32,
    start_seconds: f64,
    end_seconds: f64,
    command_seconds: Option<f64>,
    #[serde(default)]
    review_flag: String,
}

#[derive(Serialize)]
struct Outcome {
    section: String,
    period: u32,
    departure: f64,
    phrase_start: f64,
    phrase_end: f64,
    entry_seconds: Option<f64>,
    occupancy: f64,
    core_occupancy: f64,
    exit_preparation_seconds: f64,
    peak_speed: Option<f64>,
    midpoint_seconds: f64,
    seed: [f64; 2],
    midpoint_hit: bool,
    rounded_route: bool,
    error: Option<String>,
}

fn target(period: u32) -> Option<(Complex64, f64)> {
    let (re, im, radius) = match period {
        1 => (0.0, 0.0, 0.015),
        2 => (-1.0, 0.0, 0.015),
        3 => (-0.12256116687665, 0.74486176661974, 0.004),
        5 => (-0.50434017544624, 0.56276576145298, 0.001),
        8 => (-0.35910239011245, 0.61735345339883, 0.0005),
        13 => (-0.40710408308510, 0.58485284286810, 0.0001),
        _ => return None,
    };
    Some((Complex64::new(re, im), radius))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let phrases: Vec<Phrase> =
        serde_json::from_slice(&fs::read(args.next().ok_or("expected phrase JSON")?)?)?;
    let output = args.next().ok_or("expected output path")?;
    let courses: Vec<serde_json::Value> = match args.next() {
        Some(path) => serde_json::from_slice(&fs::read(path)?)?,
        None => Vec::new(),
    };
    let geodesics: Vec<serde_json::Value> = match args.next() {
        Some(path) => serde_json::from_slice(&fs::read(path)?)?,
        None => Vec::new(),
    };
    let mut report = Vec::new();
    let config = ManifoldConfig::default();
    for name in ["studio", "WvFEq7-V8Ms", "cwiWd4WbTkQ", "XrfUXjBw8Zo"] {
        if !geodesics.is_empty() && name != "XrfUXjBw8Zo" {
            continue;
        }
        let mut sequence: Vec<_> = phrases.iter().filter(|p| p.track == name).collect();
        sequence.sort_by(|a, b| a.start_seconds.total_cmp(&b.start_seconds));
        let mut passages: Vec<Phrase> = Vec::new();
        for phrase in &sequence {
            let section = phrase
                .section
                .strip_suffix("_continued")
                .unwrap_or(&phrase.section);
            if let Some(previous) = passages.last_mut().filter(|p| p.section == section) {
                previous.end_seconds = previous.end_seconds.max(phrase.end_seconds);
            } else if phrase.review_flag.is_empty() {
                let mut passage = (*phrase).clone();
                passage.section = section.to_owned();
                passages.push(passage);
            }
        }
        let passage_refs: Vec<_> = passages.iter().collect();
        // Start from the first period-1 destination to measure transfers after
        // initial placement. Continue from the actual state on every retarget.
        for (schedule, sequence, budget) in [
            ("phrase", &sequence, 100.0),
            ("phrase", &sequence, 300.0),
            ("phrase", &sequence, 600.0),
            ("midpoint", &sequence, 300.0),
            ("midpoint", &sequence, 600.0),
            ("edge_80ms", &sequence, 600.0),
            ("edge_150ms", &sequence, 600.0),
            ("metric_pacing", &sequence, 600.0),
            ("edge_and_exit", &sequence, 600.0),
            ("passage", &passage_refs, 100.0),
            ("passage", &passage_refs, 300.0),
        ] {
            if !geodesics.is_empty()
                && (budget != 600.0 || !matches!(schedule, "edge_150ms" | "metric_pacing"))
            {
                continue;
            }
            let mut legs: Vec<(f64, SteeringPath)> = Vec::new();
            let mut path_start = 0.0;
            let initial = SteeringState {
                position: target(1).unwrap().0,
                velocity: Complex64::default(),
            };
            let mut last_goal = initial.position;
            let mut last_period = 1;
            let mut previous_end = 0.0_f64;
            let mut results = Vec::new();
            let edge_limit: f64 = match schedule {
                "edge_80ms" => 0.08,
                "edge_150ms" | "edge_and_exit" | "metric_pacing" => 0.15,
                _ => 0.0,
            };
            for phrase in sequence {
                let Some((goal, _)) = target(phrase.syllables) else {
                    continue;
                };
                if !phrase.review_flag.is_empty() {
                    previous_end = previous_end.max(phrase.end_seconds);
                    continue;
                }
                let departure = if let Some(command) = phrase.command_seconds {
                    command.max(path_start)
                } else if results.is_empty() {
                    phrase.start_seconds
                } else {
                    previous_end.max(path_start)
                };
                let mut outcome = Outcome {
                    section: phrase.section.clone(),
                    period: phrase.syllables,
                    departure,
                    phrase_start: phrase.start_seconds,
                    phrase_end: phrase.end_seconds,
                    entry_seconds: None,
                    occupancy: 0.0,
                    core_occupancy: 0.0,
                    exit_preparation_seconds: 0.0,
                    peak_speed: None,
                    midpoint_seconds: (phrase.start_seconds + phrase.end_seconds) * 0.5,
                    seed: [0.; 2],
                    midpoint_hit: false,
                    rounded_route: false,
                    error: None,
                };
                if last_goal != goal {
                    let state = legs
                        .iter()
                        .rev()
                        .find(|(t, _)| *t <= departure)
                        .map_or(initial, |(t, p)| p.sample(departure - t));
                    let mut choices = vec![vec![goal]];
                    if state.position == last_goal
                        && state.velocity.norm_sqr() == 0.
                        && last_period != phrase.syllables
                    {
                        let low = last_period.min(phrase.syllables);
                        let high = last_period.max(phrase.syllables);
                        if let Some(course) = courses
                            .iter()
                            .find(|c| c["source"] == low && c["destination"] == high)
                        {
                            for choice in course["candidates"].as_array().into_iter().flatten() {
                                let Some(points) = choice["waypoints"].as_array() else {
                                    continue;
                                };
                                if points.len() != 2 {
                                    continue;
                                }
                                let p = &points[0];
                                if let (Some(x), Some(y)) = (p[0].as_f64(), p[1].as_f64()) {
                                    choices.push(vec![Complex64::new(x, y), goal]);
                                }
                            }
                        }
                    }
                    let mut planned = choices
                        .into_iter()
                        .filter_map(|points| {
                            let mut cursor = state;
                            let mut time = departure;
                            let mut peak = 0.0_f64;
                            let mut route = Vec::new();
                            for point in points {
                                let path =
                                    SteeringPath::plan(cursor, point, budget, &config).ok()?;
                                peak = peak.max(path.sampled_peak_speed(8191, &config).ok()?);
                                if peak > budget {
                                    return None;
                                }
                                let leg_start = time;
                                time += path.duration();
                                cursor = path.sample(path.duration());
                                route.push((leg_start, path));
                            }
                            Some((time, peak, route, false))
                        })
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    if state.position == last_goal && state.velocity.norm_sqr() == 0. {
                        let low = last_period.min(phrase.syllables);
                        let high = last_period.max(phrase.syllables);
                        for candidate in geodesics
                            .iter()
                            .filter(|r| r["source"] == low && r["destination"] == high)
                        {
                            let Some(raw) = candidate["points"].as_array() else {
                                continue;
                            };
                            let Some(mut points) = raw
                                .iter()
                                .map(|p| Some(Complex64::new(p[0].as_f64()?, p[1].as_f64()?)))
                                .collect::<Option<Vec<_>>>()
                            else {
                                continue;
                            };
                            if last_period > phrase.syllables {
                                points.reverse();
                            }
                            if points.first() != Some(&state.position)
                                || points.last() != Some(&goal)
                            {
                                continue;
                            }
                            let plan = if schedule == "metric_pacing" {
                                SteeringPath::plan_metric_course(&points, budget, &config)
                            } else {
                                SteeringPath::plan_course(&points, budget, &config)
                            };
                            if let Ok(path) = plan {
                                let end = departure + path.duration();
                                if planned.as_ref().is_none_or(|best| end < best.0) {
                                    let peak = path.sampled_peak_speed(16381, &config)?;
                                    if peak <= budget {
                                        planned = Some((end, peak, vec![(departure, path)], true));
                                    }
                                }
                            }
                        }
                    }
                    match planned {
                        Some((_, peak, mut route, rounded)) => {
                            if schedule == "edge_and_exit"
                                && state.position == last_goal
                                && state.velocity.norm_sqr() == 0.0
                            {
                                let (_, prior_radius) = target(last_period).unwrap();
                                let previous_settled = legs
                                    .last()
                                    .map_or(0.0, |(start, path)| start + path.duration());
                                let mut inside_prefix = 0.0;
                                for sample in 1..=50 {
                                    let offset = f64::from(sample) * 0.005;
                                    let position = route
                                        .iter()
                                        .rev()
                                        .find(|(start, _)| *start <= departure + offset)
                                        .map_or(state.position, |(start, path)| {
                                            path.sample(departure + offset - start).position
                                        });
                                    if (position - last_goal).norm() > prior_radius * 0.9 {
                                        break;
                                    }
                                    inside_prefix = offset;
                                }
                                let advance =
                                    inside_prefix.min((departure - previous_settled).max(0.0));
                                for (start, _) in &mut route {
                                    *start -= advance;
                                }
                                outcome.exit_preparation_seconds = advance;
                                outcome.departure -= advance;
                            }
                            legs.retain(|(time, _)| *time < outcome.departure);
                            legs.extend(route);
                            path_start = outcome.departure;
                            last_goal = goal;
                            last_period = phrase.syllables;
                            outcome.peak_speed = Some(peak);
                            outcome.rounded_route = rounded;
                        }
                        None => {
                            outcome.error = Some("no tested course passed the speed screen".into())
                        }
                    }
                }
                previous_end = previous_end.max(if schedule == "midpoint" {
                    outcome.midpoint_seconds
                } else {
                    phrase.end_seconds
                        - edge_limit.min((phrase.end_seconds - phrase.start_seconds) * 0.25)
                });
                results.push(outcome);
            }
            let position = |t: f64| {
                legs.iter()
                    .rev()
                    .find(|(start, _)| *start <= t)
                    .map_or(initial.position, |(start, path)| {
                        path.sample(t - start).position
                    })
            };
            for outcome in &mut results {
                let (goal, radius) = target(outcome.period).unwrap();
                let mid = position(outcome.midpoint_seconds);
                outcome.seed = [mid.re, mid.im];
                outcome.midpoint_hit = (mid - goal).norm() <= radius;
                let mut occupied = 0;
                let mut core_occupied = 0;
                let mut core_samples = 0;
                let trim = 0.15_f64.min((outcome.phrase_end - outcome.phrase_start) * 0.25);
                for tick in 0..120 {
                    let t = outcome.phrase_start
                        + (outcome.phrase_end - outcome.phrase_start) * (f64::from(tick) + 0.5)
                            / 120.;
                    let inside = (position(t) - goal).norm() <= radius;
                    if t >= outcome.phrase_start + trim && t <= outcome.phrase_end - trim {
                        core_samples += 1;
                        core_occupied += u32::from(inside);
                    }
                    if inside {
                        occupied += 1;
                        outcome.entry_seconds.get_or_insert(t);
                    }
                }
                outcome.occupancy = f64::from(occupied) / 120.;
                outcome.core_occupancy = f64::from(core_occupied) / f64::from(core_samples);
            }
            report.push(
                serde_json::json!({"track": name, "schedule": schedule, "speed_budget": budget, "phrases": results}),
            );
        }
    }
    fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
