//! Known-cue rehearsal for the bridge and finale. Cue times are relative.
use num_complex::Complex64;
use runtime_core::manifold::{induced_metric, ManifoldConfig};
use runtime_core::model_io::other_fixed_point_inverse_response;
use serde_json::json;
use std::f64::consts::PI;

fn smooth(u: f64) -> f64 {
    u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
}

fn speed(c: Complex64, v: Complex64, config: &ManifoldConfig) -> Result<f64, String> {
    let g = induced_metric(c, config)?;
    Ok((g[0][0] * v.re * v.re + 2.0 * g[0][1] * v.re * v.im + g[1][1] * v.im * v.im).sqrt())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let output = args.next().ok_or("expected output JSON path")?;
    let bass_seconds: f64 = args
        .next()
        .ok_or("expected seconds per bass figure")?
        .parse()?;
    let quarter_seconds: f64 = args
        .next()
        .ok_or("expected finale quarter-note seconds")?
        .parse()?;
    if [bass_seconds, quarter_seconds]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err("expected positive finite cue lengths".into());
    }
    let config = ManifoldConfig::default();
    // One radian remains when this approach begins. Match a slow incoming
    // orbital speed, then settle at the negative real axis.
    let radius = 1.95;
    let duration = 8.0 * bass_seconds;
    let bridge = |u: f64| {
        let carry = u * (1.0 - u).powi(3) * (1.0 + 3.0 * u);
        let angle = PI - 1.0 + smooth(u) + 0.6 * carry;
        Complex64::from_polar(radius, angle)
    };
    let mut peak = 0.0_f64;
    for i in 0..=480 {
        let u = f64::from(i) / 480.0;
        let tangent = (bridge(u + 1e-6) - bridge(u - 1e-6)) / (2e-6 * duration);
        peak = peak.max(speed(bridge(u), tangent, &config)?);
    }
    let arc: Vec<_> = (0..=8)
        .map(|i| {
            let c = bridge(f64::from(i) / 8.0);
            [c.re, c.im]
        })
        .collect();

    let cycle = 1.5 * quarter_seconds;
    let reset = 0.18;
    let excursion = 0.025;
    let seed_at = |cycles: f64, bias: f64| -> Result<_, String> {
        let phase = cycles.fract();
        let multiplier = Complex64::from_polar(1.0, 0.768 + 0.002 * cycles / 3.0);
        let shore = multiplier / 2.0 - multiplier * multiplier / 4.0;
        let rate = other_fixed_point_inverse_response(shore).ok_or("invalid scale response")?;
        let direction = rate.conj() / rate.norm();
        let span = 1.0 - reset;
        let wave = if phase < span {
            1.0 - phase / span
        } else {
            let u = (phase - span) / reset;
            smooth(u) - reset / span * (u - smooth(u))
        };
        let offset = direction * (excursion * (wave - 0.5 + bias));
        Ok((shore, shore + offset, rate * offset))
    };
    let escapes = |c: Complex64| {
        let mut z = Complex64::default();
        (0..2048).any(|_| {
            z = z * z + c;
            z.norm_sqr() > 4.0
        })
    };
    let mut best = (f64::INFINITY, 0.0);
    for i in -40..=40 {
        let bias = f64::from(i) / 100.0;
        let mut outside = [0; 3];
        for frame in 0..180 {
            outside[frame / 60] += usize::from(escapes(seed_at(frame as f64 / 60.0, bias)?.1));
        }
        let loss = outside
            .iter()
            .map(|count| (*count as f64 / 60.0 - 0.65).abs())
            .sum::<f64>();
        if loss < best.0 {
            best = (loss, bias);
        }
    }
    let mut rows = Vec::new();
    for frame in 0..=720 {
        let cycles = f64::from(frame) / 240.0;
        let (anchor, c, response) = seed_at(cycles, best.1)?;
        rows.push(json!({"time_seconds":cycles*cycle,"phase":cycles.fract(),
            "anchor":[anchor.re,anchor.im],"seed":[c.re,c.im],"escaped":escapes(c),
            "linear_log_scale_offset":response.re,"linear_turn_offset":response.im}));
    }
    let seed = Complex64::new(-0.745, 0.113);
    let camera = (1.0 - (1.0 - 4.0 * seed).sqrt()) / 2.0 + Complex64::new(0.044, 0.0);
    let dive: Vec<_> = [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0]
        .into_iter()
        .map(|zoom| json!({"seed":[seed.re,seed.im],"center":[camera.re,camera.im],"zoom":zoom}))
        .collect();
    let report = json!({"bridge":{"figure_seconds":bass_seconds,"angular_distance":1.0,
        "duration_seconds":duration,"radius":radius,"peak_sampled_intrinsic_speed":peak,
        "figure_boundary_seeds":arc},
        "finale":{"cycle_seconds":cycle,"reset_fraction":reset,"chart_excursion":excursion,"frames":rows,"bias":best.1},"dive":dive});
    std::fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
