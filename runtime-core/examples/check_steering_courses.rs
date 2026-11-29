//! Compare direct travel with courses through explicit Map waypoints.
use num_complex::Complex64;
use runtime_core::{
    direct_steering::{SteeringPath, SteeringState},
    manifold::ManifoldConfig,
};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let output = args.next().ok_or("expected output JSON path")?;
    if let Some(courses) = args.next() {
        return replay_requests(
            &output,
            &courses,
            &args.next().ok_or("expected replay report")?,
            args.next().as_deref(),
        );
    }
    let config = ManifoldConfig::default();
    let goals = [
        (1, Complex64::new(0.0, 0.0)),
        (2, Complex64::new(-1.0, 0.0)),
        (3, Complex64::new(-0.12256116687665, 0.74486176661974)),
        (5, Complex64::new(-0.50434017544624, 0.56276576145298)),
        (8, Complex64::new(-0.35910239011245, 0.61735345339883)),
        (13, Complex64::new(-0.40710408308510, 0.58485284286810)),
    ];
    let speed = 100.0;
    let mut results = Vec::new();
    for (index, (source, start)) in goals.iter().copied().enumerate() {
        for (destination, goal) in goals.iter().copied().skip(index + 1) {
            let delta = goal - start;
            let normal = Complex64::new(-delta.im, delta.re) / delta.norm();
            let mut candidates = Vec::new();
            for bend in [0.0, -0.02, 0.02, -0.10, 0.10, -0.25, 0.25] {
                let mid = (start + goal) / 2.0 + normal * bend;
                let waypoints = if bend == 0.0 {
                    vec![goal]
                } else {
                    vec![mid, goal]
                };
                let course = waypoints.iter().try_fold(
                    (start, 0.0_f64, 0.0_f64),
                    |(position, elapsed, peak), &target| -> Result<_, String> {
                        let state = SteeringState {
                            position,
                            velocity: Complex64::default(),
                        };
                        let leg = SteeringPath::plan(state, target, speed, &config)?;
                        let checked_peak = leg.sampled_peak_speed(8191, &config)?;
                        if checked_peak > speed {
                            return Err("independent sampled speed check exceeded budget".into());
                        }
                        let end = leg.sample(leg.duration());
                        assert_eq!(end.position, target);
                        assert_eq!(end.velocity, Complex64::default());
                        Ok((
                            end.position,
                            elapsed + leg.duration(),
                            peak.max(checked_peak),
                        ))
                    },
                );
                let points: Vec<_> = waypoints.iter().map(|p| [p.re, p.im]).collect();
                candidates.push(match course {
                    Ok((_, duration, peak)) => {
                        json!({"waypoints":points,"seconds":duration,"peak":peak})
                    }
                    Err(error) => json!({"waypoints":points,"error":error}),
                });
            }
            let best = candidates
                .iter()
                .enumerate()
                .filter_map(|(i, row)| row["seconds"].as_f64().map(|seconds| (i, seconds)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i);
            results.push(json!({"source":source,"destination":destination,
                "start":[start.re,start.im],"best_candidate":best,"candidates":candidates}));
        }
    }
    std::fs::write(output, serde_json::to_vec_pretty(&results)?)?;
    Ok(())
}

fn replay_requests(
    output: &str,
    courses: &str,
    report: &str,
    midpoint_source: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let courses: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(courses)?)?;
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(report)?)?;
    let events = report["events"]
        .as_array()
        .ok_or("expected replay events")?;
    let course = courses
        .iter()
        .find(|row| row["source"] == 1 && row["destination"] == 13)
        .ok_or("expected period 1 to 13 course")?;
    let best = course["best_candidate"]
        .as_u64()
        .ok_or("expected selected course")? as usize;
    let point = |row: &serde_json::Value| -> Result<Complex64, &str> {
        Ok(Complex64::new(
            row[0].as_f64().ok_or("expected real coordinate")?,
            row[1].as_f64().ok_or("expected imaginary coordinate")?,
        ))
    };
    let mut points = vec![point(&course["start"])?];
    for row in course["candidates"][best]["waypoints"]
        .as_array()
        .ok_or("expected waypoints")?
    {
        points.push(point(row)?);
    }
    let config = ManifoldConfig::default();
    let mut legs = Vec::new();
    let mut current_period = 1;
    let mut available = 0.0_f64;
    for event in events {
        let period = event["destination"]
            .as_u64()
            .ok_or("expected requested period")?;
        if period == current_period {
            continue;
        }
        let request = event["first_departure_request_seconds"]
            .as_f64()
            .ok_or("expected request time")?;
        if request < available {
            return Err("replay requests overlap a course".into());
        }
        let mut elapsed = request;
        let mut route = points.clone();
        if period == 1 {
            route.reverse();
        }
        for pair in route.windows(2) {
            let path = SteeringPath::plan(
                SteeringState {
                    position: pair[0],
                    velocity: Complex64::default(),
                },
                pair[1],
                100.0,
                &config,
            )?;
            let leg_start = elapsed;
            elapsed += path.duration();
            legs.push((leg_start, path));
        }
        available = elapsed;
        current_period = period;
    }
    let mut scores = Vec::new();
    for event in events {
        let start = event["heldout_start_seconds"]
            .as_f64()
            .ok_or("expected passage start")?;
        let end = event["heldout_end_seconds"]
            .as_f64()
            .ok_or("expected passage end")?;
        let period = event["destination"].as_u64().ok_or("expected period")?;
        let (goal, radius) = if period == 1 {
            (points[0], 0.015)
        } else {
            (*points.last().unwrap(), 0.0001)
        };
        let mut hit = 0.0;
        let mut weighted_hit = 0.0;
        let mut weights = 0.0;
        let mut entry = None;
        for frame in 0..600 {
            let progress = (f64::from(frame) + 0.5) / 600.0;
            let t = start + progress * (end - start);
            let position = legs
                .iter()
                .rev()
                .find(|(departure, _)| *departure <= t)
                .map_or(points[0], |(departure, path)| {
                    path.sample(t - departure).position
                });
            let weight = (progress.min(1.0 - progress) / 0.2).clamp(0.0, 1.0);
            weights += weight;
            if (position - goal).norm() <= radius {
                entry.get_or_insert(t);
                hit += 1.0;
                weighted_hit += weight;
            }
        }
        scores.push(json!({"occurrence":event["occurrence"],"period":period,
            "full_occupancy":hit/600.0,"edge_weighted_occupancy":weighted_hit/weights,
            "first_sample_in_target_seconds":entry}));
    }
    if let Some(source) = midpoint_source {
        let mut rows: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(source)?)?;
        for row in &mut rows {
            let time = row["midpoint_seconds"]
                .as_f64()
                .ok_or("expected midpoint")?;
            let position = legs
                .iter()
                .rev()
                .find(|(departure, _)| *departure <= time)
                .map_or(points[0], |(departure, path)| {
                    path.sample(time - departure).position
                });
            let destination = events
                .iter()
                .rev()
                .find(|event| {
                    event["first_departure_request_seconds"]
                        .as_f64()
                        .is_some_and(|request| request <= time)
                })
                .and_then(|event| event["destination"].as_u64())
                .unwrap_or(1);
            row["seed"] = json!([position.re, position.im]);
            row["destination"] = json!(destination);
        }
        std::fs::write(output, serde_json::to_vec_pretty(&rows)?)?;
    } else {
        std::fs::write(output, serde_json::to_vec_pretty(&scores)?)?;
    }
    Ok(())
}
