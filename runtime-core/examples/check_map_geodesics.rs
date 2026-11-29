//! Estimate short Map Surface paths using the same metric as steering.
#[path = "../src/map_navigation/search.rs"]
mod search;

use num_complex::Complex64;
use runtime_core::manifold::{induced_metric, ManifoldConfig};
use serde_json::json;

fn length(a: Complex64, b: Complex64, samples: u32, config: &ManifoldConfig) -> Option<f64> {
    let d = (b - a) / f64::from(samples);
    let mut sum = 0.0;
    for i in 0..samples {
        let g = induced_metric(a + (f64::from(i) + 0.5) * d, config).ok()?;
        sum += (g[0][0] * d.re * d.re + 2.0 * g[0][1] * d.re * d.im + g[1][1] * d.im * d.im).sqrt();
    }
    sum.is_finite().then_some(sum)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args().nth(1).ok_or("expected output path")?;
    let config = ManifoldConfig::default();
    let centers = [
        (1, Complex64::new(0.0, 0.0)),
        (2, Complex64::new(-1.0, 0.0)),
        (3, Complex64::new(-0.12256116687665, 0.74486176661974)),
        (5, Complex64::new(-0.50434017544624, 0.56276576145298)),
        (8, Complex64::new(-0.35910239011245, 0.61735345339883)),
        (13, Complex64::new(-0.40710408308510, 0.58485284286810)),
    ];
    let mut report = Vec::new();
    for side in [51_usize, 101] {
        let spacing = 2.0 / (side - 1) as f64;
        let mut points: Vec<_> = (0..side * side)
            .map(|i| {
                Complex64::new(
                    -1.55 + (i % side) as f64 * spacing,
                    -0.65 + (i / side) as f64 * spacing,
                )
            })
            .collect();
        points.extend(centers.iter().map(|(_, p)| *p));
        let first_center = side * side;
        let mut edges = vec![Vec::new(); points.len()];
        let mut connect = |i: usize, j: usize| {
            if let Some(cost) = length(points[i], points[j], 24, &config) {
                edges[i].push((j, cost));
                edges[j].push((i, cost));
            }
        };
        for i in 0..first_center {
            let (x, y) = ((i % side) as isize, (i / side) as isize);
            for (dx, dy) in [
                (1, 0),
                (0, 1),
                (1, 1),
                (-1, 1),
                (2, 1),
                (-2, 1),
                (1, 2),
                (-1, 2),
            ] {
                let (xx, yy) = (x + dx, y + dy);
                if xx >= 0 && yy >= 0 && xx < side as isize && yy < side as isize {
                    connect(i, yy as usize * side + xx as usize);
                }
            }
        }
        for i in first_center..points.len() {
            for j in 0..first_center {
                if (points[i] - points[j]).norm() <= 2.0 * spacing {
                    connect(i, j);
                }
            }
        }
        for (from, to) in [(1, 2), (2, 3), (3, 5), (5, 8), (8, 13), (1, 13)] {
            let index =
                |n| first_center + centers.iter().position(|(period, _)| *period == n).unwrap();
            let (a, b) = (index(from), index(to));
            let solved = search::search(
                points.len(),
                a,
                |i| i == b,
                |i| edges[i].iter().copied(),
                |_| None,
                |_| true,
                search::SearchLimits {
                    budget: f64::INFINITY,
                    prune_with_bound: false,
                },
            );
            let check = |samples| {
                solved.path.windows(2).try_fold(0.0, |sum, pair| {
                    Some(sum + length(points[pair[0]], points[pair[1]], samples, &config)?)
                })
            };
            let walked = (!solved.path.is_empty()).then(|| check(256)).flatten();
            let direct = length(points[a], points[b], 16384, &config);
            report.push(json!({"source":from,"destination":to,"grid_spacing":spacing,
                "direct_metric_length":direct,"route_metric_length":walked,
                "graph_estimate":solved.cost,"expanded":solved.counts.expanded,
                "points":solved.path.iter().map(|&i| [points[i].re,points[i].im]).collect::<Vec<_>>()}));
            println!("{side} {from}->{to}: {direct:?} -> {walked:?}");
        }
    }
    std::fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
