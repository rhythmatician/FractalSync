//! Small metric-grid path prototype for the recovered Verse 2 anchor.
//! The grid gives an approximate shortest path, not an exact geodesic or a
//! manifold spline; segments may have corners. Audio drive remains recorded.
use crate::manifold::{induced_metric, ManifoldConfig};
use crate::map_navigation::search::{search, SearchLimits};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathPoint {
    pub id: String,
    pub time: f64,
    pub c_re: f64,
    pub c_im: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathPlan {
    pub interpolation: String,
    pub points: Vec<PathPoint>,
    pub reference_points: Vec<PathPoint>,
}

#[derive(Clone, Debug)]
pub struct MetricRoute {
    pub points: Vec<C>,
    pub distances: Vec<f64>,
}

fn edge_length(a: C, b: C, ga: [[f64; 2]; 2], gb: [[f64; 2]; 2]) -> Option<f64> {
    let d = b - a;
    let g00 = (ga[0][0] + gb[0][0]) * 0.5;
    let g01 = (ga[0][1] + gb[0][1]) * 0.5;
    let g11 = (ga[1][1] + gb[1][1]) * 0.5;
    let value = g00 * d.re * d.re + 2.0 * g01 * d.re * d.im + g11 * d.im * d.im;
    (value.is_finite() && value > 0.0).then_some(value.sqrt())
}

/// Approximate a local shortest metric path with an 8-neighbor grid and
/// exact endpoints. The bounded grid and endpoint metric quadrature are
/// approximations, so convergence must be evaluated separately.
pub fn map_metric_grid_route(
    start: C,
    end: C,
    config: &ManifoldConfig,
) -> Result<MetricRoute, String> {
    if !start.re.is_finite() || !start.im.is_finite() || !end.re.is_finite() || !end.im.is_finite()
    {
        return Err("path contains nonfinite coordinates".into());
    }
    if (end - start).norm() < 1e-14 {
        induced_metric(start, config)?;
        return Ok(MetricRoute {
            points: vec![start],
            distances: vec![0.0],
        });
    }
    const N: usize = 13;
    let width = (end.re - start.re).abs().max(0.02);
    let height = (end.im - start.im).abs().max(0.02);
    let min_re = start.re.min(end.re) - width * 0.2;
    let max_re = start.re.max(end.re) + width * 0.2;
    let min_im = start.im.min(end.im) - height * 0.2;
    let max_im = start.im.max(end.im) + height * 0.2;
    let mut points = Vec::with_capacity(N * N + 2);
    for y in 0..N {
        for x in 0..N {
            points.push(C::new(
                min_re + (max_re - min_re) * x as f64 / (N - 1) as f64,
                min_im + (max_im - min_im) * y as f64 / (N - 1) as f64,
            ));
        }
    }
    let a = points.len();
    points.push(start);
    let b = points.len();
    points.push(end);
    let metrics: Vec<_> = points
        .iter()
        .map(|&p| induced_metric(p, config).ok())
        .collect();
    if metrics[a].is_none() || metrics[b].is_none() {
        return Err("path endpoint has no valid Map Surface metric".into());
    }
    let mut edges = vec![Vec::<(usize, f64)>::new(); points.len()];
    let mut connect = |i: usize, j: usize| {
        if let (Some(gi), Some(gj)) = (metrics[i], metrics[j]) {
            if let Some(cost) = edge_length(points[i], points[j], gi, gj) {
                edges[i].push((j, cost));
                edges[j].push((i, cost));
            }
        }
    };
    for y in 0..N {
        for x in 0..N {
            let i = y * N + x;
            for (dx, dy) in [(1_isize, 0_isize), (0, 1), (1, 1), (-1, 1)] {
                let xx = x as isize + dx;
                let yy = y as isize + dy;
                if (0..N as isize).contains(&xx) && (0..N as isize).contains(&yy) {
                    connect(i, yy as usize * N + xx as usize);
                }
            }
        }
    }
    for endpoint in [a, b] {
        let mut nearest: Vec<_> = (0..N * N).filter(|&i| metrics[i].is_some()).collect();
        nearest.sort_by(|&i, &j| {
            (points[i] - points[endpoint])
                .norm_sqr()
                .total_cmp(&(points[j] - points[endpoint]).norm_sqr())
        });
        for &i in nearest.iter().take(9) {
            connect(endpoint, i);
        }
    }
    let result = search(
        points.len(),
        a,
        |i| i == b,
        |i| edges[i].iter().copied(),
        |_| None,
        |_| true,
        SearchLimits {
            budget: f64::INFINITY,
            prune_with_bound: false,
        },
    );
    if result.path.is_empty() {
        return Err("no metric-grid route between path points".into());
    }
    let route_points: Vec<_> = result.path.iter().map(|&i| points[i]).collect();
    let mut distances = vec![0.0];
    for pair in result.path.windows(2) {
        let cost = edge_length(
            points[pair[0]],
            points[pair[1]],
            metrics[pair[0]].unwrap(),
            metrics[pair[1]].unwrap(),
        )
        .ok_or("invalid path edge")?;
        distances.push(distances.last().copied().unwrap() + cost);
    }
    Ok(MetricRoute {
        points: route_points,
        distances,
    })
}

pub fn sample_metric_route(route: &MetricRoute, progress: f64) -> Result<C, String> {
    if route.points.is_empty()
        || route.points.len() != route.distances.len()
        || !progress.is_finite()
    {
        return Err("invalid metric route".into());
    }
    let last = route.points.len() - 1;
    if last == 0 {
        return Ok(route.points[0]);
    }
    let u = progress.clamp(0.0, 1.0);
    let eased = u.powi(4) * (35.0 + u * (-84.0 + u * (70.0 - 20.0 * u)));
    let distance = eased * route.distances[last];
    let right = route
        .distances
        .partition_point(|&d| d <= distance)
        .min(last);
    if right == 0 {
        return Ok(route.points[0]);
    }
    let left = right - 1;
    let span = route.distances[right] - route.distances[left];
    if span <= 0.0 {
        return Err("invalid metric route distance".into());
    }
    let w = ((distance - route.distances[left]) / span).clamp(0.0, 1.0);
    Ok(route.points[left] + (route.points[right] - route.points[left]) * w)
}

fn validate(plan: &PathPlan, frames: usize, fps: f64) -> Result<(), String> {
    if plan.interpolation != "map_metric_grid"
        || !fps.is_finite()
        || fps <= 0.0
        || plan.points.len() < 2
        || plan.points.len() > 512
        || plan.points.len() != plan.reference_points.len()
        || frames as f64 / fps < 203.55
    {
        return Err("invalid Verse 2 path or score clock".into());
    }
    if (plan.points[0].time - 178.68).abs() > 1e-9
        || (plan.points.last().unwrap().time - 203.55).abs() > 1e-9
    {
        return Err("Verse 2 path must span both cue boundaries".into());
    }
    let mut ids = std::collections::HashSet::new();
    for (i, (p, r)) in plan.points.iter().zip(&plan.reference_points).enumerate() {
        if p.id.is_empty()
            || !ids.insert(&p.id)
            || p.id != r.id
            || p.time != r.time
            || !p.time.is_finite()
            || !p.c_re.is_finite()
            || !p.c_im.is_finite()
            || !r.c_re.is_finite()
            || !r.c_im.is_finite()
            || (i > 0 && p.time <= plan.points[i - 1].time)
        {
            return Err("path IDs and times must be fixed, finite and strictly ordered".into());
        }
    }
    Ok(())
}

pub fn apply_verse2_path(
    frames: &[[f64; 10]],
    fps: f64,
    plan: &PathPlan,
    config: &ManifoldConfig,
) -> Result<Vec<[f64; 10]>, String> {
    validate(plan, frames.len(), fps)?;
    if plan.points == plan.reference_points {
        return Ok(frames.to_vec());
    }
    // Unchanged intervals produce exactly zero delta and need no path search.
    let mut routes = Vec::new();
    for (reference, points) in plan.reference_points.windows(2).zip(plan.points.windows(2)) {
        if reference == points {
            routes.push(None);
            continue;
        }
        let original = map_metric_grid_route(
            C::new(reference[0].c_re, reference[0].c_im),
            C::new(reference[1].c_re, reference[1].c_im),
            config,
        )?;
        let edited = map_metric_grid_route(
            C::new(points[0].c_re, points[0].c_im),
            C::new(points[1].c_re, points[1].c_im),
            config,
        )?;
        routes.push(Some((original, edited)));
    }
    let mut out = frames.to_vec();
    for (i, frame) in out.iter_mut().enumerate() {
        let t = i as f64 / fps;
        if !(178.68..203.55).contains(&t) {
            continue;
        }
        let segment = plan
            .points
            .partition_point(|p| p.time <= t)
            .saturating_sub(1)
            .min(routes.len() - 1);
        let a = plan.points[segment].time;
        let b = plan.points[segment + 1].time;
        let progress = ((t - a) / (b - a)).clamp(0.0, 1.0);
        let Some((original, edited)) = &routes[segment] else {
            continue;
        };
        let delta =
            sample_metric_route(edited, progress)? - sample_metric_route(original, progress)?;
        frame[0] += delta.re;
        frame[1] += delta.im;
        if !frame[0].is_finite() || !frame[1].is_finite() {
            return Err("path edit produced a nonfinite seed".into());
        }
    }
    Ok(out)
}
