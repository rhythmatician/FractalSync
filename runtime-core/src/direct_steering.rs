//! Kinematic waypoint motion in the Map chart.

use crate::manifold::{induced_metric, ManifoldConfig};
use num_complex::Complex64;

#[derive(Clone, Copy, Debug)]
pub struct SteeringState {
    pub position: Complex64,
    pub velocity: Complex64,
}

#[derive(Clone, Debug)]
pub struct SteeringPath {
    start: SteeringState,
    goal: Complex64,
    duration: f64,
    course: Vec<Complex64>,
    arc: Vec<(f64, f64)>,
}

impl SteeringPath {
    /// Plan a smooth path with an estimated intrinsic speed budget. Check the
    /// metric along the path on a finite grid, with headroom for interpolation.
    /// The check is a screen, not a certificate of the metric between samples.
    pub fn plan(
        start: SteeringState,
        goal: Complex64,
        max_speed: f64,
        config: &ManifoldConfig,
    ) -> Result<Self, String> {
        if !max_speed.is_finite() || max_speed <= 0.0 {
            return Err("expected a positive finite speed budget".into());
        }
        if !(start.position.norm() < 2.0 && goal.norm() < 2.0) || !start.velocity.norm().is_finite()
        {
            return Err("expected finite steering state inside the Map chart".into());
        }
        let mut path = Self {
            start,
            goal,
            duration: 0.04,
            course: Vec::new(),
            arc: Vec::new(),
        };
        for _ in 0..14 {
            // The quintic Bézier control polygon stays in the chart when its
            // endpoints and both velocity control points are in the disk.
            if (start.position + start.velocity * (path.duration * 0.4)).norm() >= 2.0 {
                return Err("the steering turn would leave the Map chart".into());
            }
            let peak = path
                .sampled_peak_speed(4096, config)?
                .max(path.sampled_peak_speed(4093, config)?);
            if peak <= max_speed * 0.8 {
                return Ok(path);
            }
            path.duration *= (peak / (max_speed * 0.75)).clamp(1.1, 8.0);
        }
        Err("could not fit the steering turn to the speed budget".into())
    }

    /// Time a smooth interpolant through a sampled Map route from rest.
    pub fn plan_course(
        points: &[Complex64],
        max_speed: f64,
        config: &ManifoldConfig,
    ) -> Result<Self, String> {
        if points.len() < 2
            || points.iter().any(|p| !(p.norm() < 2.0))
            || !max_speed.is_finite()
            || max_speed <= 0.0
        {
            return Err("invalid steering course".into());
        }
        let mut path = Self {
            start: SteeringState {
                position: points[0],
                velocity: Complex64::default(),
            },
            goal: points[points.len() - 1],
            duration: 1.0,
            course: points.to_vec(),
            arc: Vec::new(),
        };
        for i in 0..points.len() - 1 {
            let [a, b, c, d] = path.course_controls(i);
            if [a, b, c, d].iter().any(|p| p.norm() >= 2.0) {
                return Err("rounded course would leave the Map chart".into());
            }
        }
        let peak = path
            .sampled_peak_speed(8192, config)?
            .max(path.sampled_peak_speed(8191, config)?);
        path.duration = (peak / (max_speed * 0.75)).max(0.04);
        Ok(path)
    }

    /// Pace the rounded curve using a sampled intrinsic arc-length integral.
    pub fn plan_metric_course(
        points: &[Complex64],
        budget: f64,
        config: &ManifoldConfig,
    ) -> Result<Self, String> {
        let mut path = Self::plan_course(points, budget, config)?;
        let mut length = 0.0;
        for index in 0..=8192 {
            let (position, tangent) = path.course_geometry(f64::from(index) / 8192.0);
            let g = induced_metric(position, config)?;
            let (x, y) = (tangent.re, tangent.im);
            let rate = (x * (g[0][0] * x + g[0][1] * y) + y * (g[1][0] * x + g[1][1] * y)).sqrt();
            if !rate.is_finite() || rate <= 0.0 {
                return Err("invalid tangent speed on rounded course".into());
            }
            if let Some(&(_, previous)) = path.arc.last() {
                length += (previous + rate) / 16384.0;
            }
            path.arc.push((length, rate));
        }
        path.duration = (1.875 * length / (0.75 * budget)).max(0.04);
        let peak = path
            .sampled_peak_speed(8191, config)?
            .max(path.sampled_peak_speed(16381, config)?);
        path.duration *= (peak / (0.75 * budget)).max(1.0);
        Ok(path)
    }

    fn arc_parameter(&self, progress: f64) -> (f64, f64) {
        let Some(&(length, _)) = self.arc.last() else {
            return (progress, 1.0);
        };
        let target = length * progress.clamp(0.0, 1.0);
        let i = self
            .arc
            .partition_point(|p| p.0 < target)
            .clamp(1, self.arc.len() - 1);
        let (left, v0) = self.arc[i - 1];
        let (_, v1) = self.arc[i];
        // Invert the integral of linear speed so the inverse has a continuous tangent.
        let area = (target - left).max(0.0) * 8192.0;
        let v = (v0 * v0 + 2.0 * (v1 - v0) * area).max(0.0).sqrt();
        let fraction = (2.0 * area / (v0 + v)).clamp(0.0, 1.0);
        (
            (i as f64 - 1.0 + fraction) / 8192.0,
            length / (v0 + (v1 - v0) * fraction),
        )
    }

    fn course_geometry(&self, progress: f64) -> (Complex64, Complex64) {
        let segments = self.course.len() - 1;
        let value = progress * segments as f64;
        let i = (value as usize).min(segments - 1);
        let t = value - i as f64;
        let w = 1.0 - t;
        let [a, b, c, d] = self.course_controls(i);
        (
            a * w.powi(3) + b * (3.0 * w * w * t) + c * (3.0 * w * t * t) + d * t.powi(3),
            ((b - a) * w * w + (c - b) * (2.0 * w * t) + (d - c) * t * t) * (3.0 * segments as f64),
        )
    }

    fn course_controls(&self, i: usize) -> [Complex64; 4] {
        let a = self.course[i];
        let d = self.course[i + 1];
        let previous = self.course[i.saturating_sub(1)];
        let next = self.course[(i + 2).min(self.course.len() - 1)];
        [a, a + (d - previous) / 6.0, d - (next - a) / 6.0, d]
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Analytic position and velocity. A replacement path can start at any
    /// returned state, preserving both values exactly at the switch.
    pub fn sample(&self, elapsed: f64) -> SteeringState {
        if elapsed <= 0.0 {
            return self.start;
        }
        if elapsed >= self.duration {
            return SteeringState {
                position: self.goal,
                velocity: Complex64::default(),
            };
        }
        let u = elapsed / self.duration;
        let smooth = u.powi(3) * (10.0 - 15.0 * u + 6.0 * u * u);
        let smooth_derivative = 30.0 * u * u * (1.0 - u).powi(2);
        if !self.course.is_empty() {
            let (progress, derivative) = self.arc_parameter(smooth);
            let (position, tangent) = self.course_geometry(progress);
            return SteeringState {
                position,
                velocity: tangent * (derivative * smooth_derivative / self.duration),
            };
        }
        let carry = u * (1.0 - u).powi(3) * (1.0 + 3.0 * u);
        let carry_derivative = (1.0 - u).powi(2) * (1.0 + 2.0 * u - 15.0 * u * u);
        let delta = self.goal - self.start.position;
        SteeringState {
            position: self.start.position
                + delta * smooth
                + self.start.velocity * (self.duration * carry),
            velocity: delta * (smooth_derivative / self.duration)
                + self.start.velocity * carry_derivative,
        }
    }

    pub fn sampled_peak_speed(
        &self,
        intervals: u32,
        config: &ManifoldConfig,
    ) -> Result<f64, String> {
        if intervals == 0 {
            return Err("expected positive metric sample count".into());
        }
        (0..=intervals).try_fold(0.0_f64, |peak, index| {
            let state = self.sample(self.duration * f64::from(index) / f64::from(intervals));
            let g = induced_metric(state.position, config)?;
            let (x, y) = (state.velocity.re, state.velocity.im);
            let speed = (x * (g[0][0] * x + g[0][1] * y) + y * (g[1][0] * x + g[1][1] * y)).sqrt();
            if !speed.is_finite() {
                return Err("nonfinite Map Surface speed".into());
            }
            Ok(peak.max(speed))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_course_keeps_velocity_through_waypoint() {
        let _raster_guard = crate::distance_field::global_test_mutex()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let config = ManifoldConfig::default();
        let points = [
            Complex64::new(-0.1, 0.0),
            Complex64::new(-0.11, 0.01),
            Complex64::new(-0.13, 0.0),
        ];
        let path = SteeringPath::plan_course(&points, 30.0, &config).unwrap();
        let mid = path.duration() / 2.0;
        let join = path.sample(mid);
        assert_eq!(join.position, points[1]);
        assert!(join.velocity.norm() > 0.0);
        for offset in [-1e-8, 1e-8] {
            assert!((path.sample(mid + offset).velocity - join.velocity).norm() < 1e-5);
        }
        assert_eq!(path.sample(path.duration()).velocity, Complex64::default());
    }

    #[test]
    fn changing_destinations_preserves_position_and_velocity() {
        let _raster_guard = crate::distance_field::global_test_mutex()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let config = ManifoldConfig::default();
        let start = SteeringState {
            position: Complex64::new(-0.1, 0.0),
            velocity: Complex64::default(),
        };
        let goal = Complex64::new(-0.13, 0.025);
        let first = SteeringPath::plan(start, goal, 30.0, &config).unwrap();
        let mid = first.sample(first.duration() * 0.5);
        assert!(mid.velocity.norm() > 0.0);
        let next = SteeringPath::plan(mid, start.position, 30.0, &config).unwrap();
        assert_eq!(next.sample(0.0).position, mid.position);
        assert_eq!(next.sample(0.0).velocity, mid.velocity);
        let h = 1e-7;
        let finite_difference = (next.sample(h).position - mid.position) / h;
        assert!((finite_difference - mid.velocity).norm() < 1e-5);
        let end = next.sample(next.duration());
        assert_eq!(end.position, start.position);
        assert_eq!(end.velocity, Complex64::default());
    }
}
