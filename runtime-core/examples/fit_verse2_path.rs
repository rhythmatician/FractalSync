//! Fit a bounded metric-grid waypoint prototype to recovered Verse 2 base c.
use num_complex::Complex64 as C;
use runtime_core::choreography_path::{
    map_metric_grid_route, sample_metric_route, MetricRoute, PathPoint,
};
use runtime_core::manifold::{induced_metric, ManifoldConfig};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{env, fs};

#[derive(Deserialize)]
struct Signal {
    id: String,
    values: Vec<f64>,
}
#[derive(Deserialize)]
struct Trace {
    reference_sha256: String,
    bands_sha256: String,
    source_bands_sha256: String,
    sample_rate_hz: f64,
    start_seconds: f64,
    end_seconds: f64,
    signals: Vec<Signal>,
}

struct Segment {
    route: MetricRoute,
    worst_error: f64,
    worst_index: Option<usize>,
}

fn sample_base(t: f64, start: f64, fps: f64, values: &[C]) -> C {
    let x = ((t - start) * fps).clamp(0.0, (values.len() - 1) as f64);
    let left = x.floor() as usize;
    let right = (left + 1).min(values.len() - 1);
    let u = x - left as f64;
    values[left] + (values[right] - values[left]) * u
}

fn build_segment(
    a: &PathPoint,
    b: &PathPoint,
    times: &[f64],
    values: &[C],
    metrics: &[[[f64; 2]; 2]],
    config: &ManifoldConfig,
) -> Result<Segment, String> {
    let route = map_metric_grid_route(C::new(a.c_re, a.c_im), C::new(b.c_re, b.c_im), config)?;
    let mut worst_error = 0.0;
    let mut worst_index = None;
    for (i, &t) in times.iter().enumerate() {
        if t <= a.time + 1e-9 || t >= b.time - 1e-9 {
            continue;
        }
        let v = sample_metric_route(&route, (t - a.time) / (b.time - a.time))?;
        let d = v - values[i];
        let g = metrics[i];
        let square = g[0][0] * d.re * d.re + 2.0 * g[0][1] * d.re * d.im + g[1][1] * d.im * d.im;
        if !square.is_finite() || square < -1e-10 {
            return Err("invalid local metric error".into());
        }
        let error = square.max(0.0).sqrt();
        if error > worst_error {
            worst_error = error;
            worst_index = Some(i);
        }
    }
    Ok(Segment {
        route,
        worst_error,
        worst_index,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [trace_path, phrase_path, overrides_path, output] = args.as_slice() else {
        return Err("expected trace, phrase annotations, onset overrides, output".into());
    };
    let trace: Trace = serde_json::from_slice(&fs::read(trace_path)?)?;
    let phrases: Vec<Value> = serde_json::from_slice(&fs::read(phrase_path)?)?;
    let overrides: Vec<[f64; 2]> = serde_json::from_slice(&fs::read(overrides_path)?)?;
    if trace.sample_rate_hz != 60.0 {
        return Err("expected 60 Hz studio trace".into());
    }
    let re = &trace
        .signals
        .iter()
        .find(|x| x.id == "seed_base_re")
        .ok_or("missing base re")?
        .values;
    let im = &trace
        .signals
        .iter()
        .find(|x| x.id == "seed_base_im")
        .ok_or("missing base im")?
        .values;
    if re.len() != 1492 || im.len() != re.len() {
        return Err("invalid recovered Verse 2 trace".into());
    }
    let values: Vec<C> = re.iter().zip(im).map(|(&x, &y)| C::new(x, y)).collect();
    let times: Vec<f64> = (0..values.len())
        .map(|i| trace.start_seconds + i as f64 / trace.sample_rate_hz)
        .collect();
    let config = ManifoldConfig::default();
    let metrics: Vec<_> = values
        .iter()
        .map(|&z| induced_metric(z, &config))
        .collect::<Result<_, _>>()?;
    let mut points = Vec::new();
    let mut pins = Vec::new();
    for phrase in phrases {
        let Some(original) = phrase["start_seconds"].as_f64() else {
            continue;
        };
        if !(178.68..203.55).contains(&original) {
            continue;
        }
        let corrected = overrides
            .iter()
            .find(|v| (v[0] - original).abs() < 0.001)
            .map_or(original, |v| v[1]);
        let id = format!("lyric-{:02}", points.len() + 1);
        let seed = sample_base(
            corrected,
            trace.start_seconds,
            trace.sample_rate_hz,
            &values,
        );
        pins.push(json!({"id":id,"time":corrected,"syllables":phrase["syllables"]}));
        points.push(PathPoint {
            id,
            time: corrected,
            c_re: seed.re,
            c_im: seed.im,
        });
    }
    points.sort_by(|a, b| a.time.total_cmp(&b.time));
    if points.first().map(|p| p.time) != Some(178.68) {
        return Err("missing Verse 2 first lyric pin".into());
    }
    let end = sample_base(
        trace.end_seconds,
        trace.start_seconds,
        trace.sample_rate_hz,
        &values,
    );
    points.push(PathPoint {
        id: "verse-end".into(),
        time: 203.55,
        c_re: end.re,
        c_im: end.im,
    });
    if points.windows(2).any(|p| p[0].time >= p[1].time) {
        return Err("duplicate lyric pin times".into());
    }
    let mut segments: Vec<Segment> = points
        .windows(2)
        .map(|w| build_segment(&w[0], &w[1], &times, &values, &metrics, &config))
        .collect::<Result<_, _>>()?;
    const TARGET: f64 = 0.15;
    const MAX_POINTS: usize = 512;
    while points.len() < MAX_POINTS {
        let Some((index, worst)) = segments
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.worst_error.total_cmp(&b.1.worst_error))
        else {
            break;
        };
        if worst.worst_error <= TARGET {
            break;
        }
        let Some(sample) = worst.worst_index else {
            break;
        };
        let seed = values[sample];
        let time = times[sample];
        let inserted = PathPoint {
            id: format!("fit-frame-{}", (time * 60.0).round() as usize),
            time,
            c_re: seed.re,
            c_im: seed.im,
        };
        let left = build_segment(
            &points[index],
            &inserted,
            &times,
            &values,
            &metrics,
            &config,
        )?;
        let right = build_segment(
            &inserted,
            &points[index + 1],
            &times,
            &values,
            &metrics,
            &config,
        )?;
        points.insert(index + 1, inserted);
        segments.remove(index);
        segments.insert(index, right);
        segments.insert(index, left);
    }
    let mut local_errors = Vec::new();
    let mut complex_errors = Vec::new();
    for (i, &t) in times.iter().enumerate() {
        let k = points
            .partition_point(|p| p.time <= t)
            .saturating_sub(1)
            .min(segments.len() - 1);
        let a = &points[k];
        let b = &points[k + 1];
        let predicted = sample_metric_route(&segments[k].route, (t - a.time) / (b.time - a.time))?;
        let d = predicted - values[i];
        let g = metrics[i];
        complex_errors.push(d.norm());
        local_errors.push(
            (g[0][0] * d.re * d.re + 2.0 * g[0][1] * d.re * d.im + g[1][1] * d.im * d.im)
                .max(0.0)
                .sqrt(),
        );
    }
    let worst_local_index = local_errors
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    let worst_complex_index = complex_errors
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    let worst_local_time = times[worst_local_index];
    let worst_complex_time = times[worst_complex_index];
    local_errors.sort_by(f64::total_cmp);
    complex_errors.sort_by(f64::total_cmp);
    let max_local = *local_errors.last().unwrap();
    let max_complex = *complex_errors.last().unwrap();
    let p95 = local_errors[(0.95 * (local_errors.len() - 1) as f64).round() as usize];
    fs::write(
        output,
        serde_json::to_vec(
            &json!({"reference_sha256":trace.reference_sha256,"bands_sha256":trace.bands_sha256,"source_bands_sha256":trace.source_bands_sha256,
      "interpolation":"map_metric_grid","reference_points":points,"points":points,"pins":pins,
      "fit":{"sample_count":times.len(),"target_local_metric_error":TARGET,"target_met":max_local<=TARGET,"max_local_metric_error":max_local,"p95_local_metric_error":p95,"max_complex_error":max_complex,"worst_local_time":worst_local_time,"worst_complex_time":worst_complex_time,"max_points":MAX_POINTS,
      "metric_error":"sqrt(delta^T G(reference) delta): local tangent metric estimate, not exact geodesic distance","path":"13x13 bounded 8-neighbor metric grid with piecewise-linear edges and smooth waypoint timing; not a manifold spline"}}),
        )?,
    )?;
    Ok(())
}
