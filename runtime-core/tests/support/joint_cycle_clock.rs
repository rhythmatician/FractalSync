//! Research-only harmonic profile clock for #343.
//!
//! A supplied 3:4 hypothesis and one observed frequency seed define the scope.
//! Each channel has a learned DC and harmonic waveform. Only the local rate
//! (and optionally its slope) is shared. This is not meter discovery or a new
//! production CycleBank. Free sine/cosine coefficients leave phase origin
//! unidentified; `theta` is integrated, never rephased to a fitted waveform.

use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

const MULTIPLIERS: [f64; 2] = [3.0, 4.0];
const F_MIN: f64 = 0.45;
const F_MAX: f64 = 0.85;
const SLOPE_MAX: f64 = 0.06;
const REFIT_HOPS: usize = 16;
const WINDOW_CYCLES: f64 = 2.0;
const MAX_RESIDUAL_FRACTION: f64 = 0.15;
const MAX_HOLD_SECONDS: f64 = 0.7;

#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub harmonics: usize,
    pub chirp: bool,
}

#[derive(Clone, Copy)]
struct Sample {
    t: f64,
    x: [f64; 2],
}

#[derive(Clone)]
struct Profile {
    f_mid: f64,
    slope: f64,
    midpoint: f64,
    beta: [Vec<f64>; 2],
    residual_fraction: [f64; 2],
    cost: f64,
}

/// Continuous phase trajectory plus the separately refitted waveform model.
#[derive(Clone)]
pub struct ProfileClock {
    pub theta: f64,
    pub hz: f64,
    pub slope: f64,
    pub accepted_fits: usize,
    pub rejected_fits: usize,
    pub boundary_fits: usize,
    pub last_residual_fraction: [f64; 2],
    pub last_fit_seconds: f64,
    policy: Policy,
    window_seconds: f64,
    hop_seconds: f64,
    previous_t: f64,
    samples: VecDeque<Sample>,
    hops: usize,
    last_supported: Option<f64>,
    latest: Option<Profile>,
}

impl ProfileClock {
    pub fn new(t: f64, seed_hz: f64, hop_seconds: f64, policy: Policy) -> Self {
        assert!(t.is_finite() && (F_MIN..=F_MAX).contains(&seed_hz));
        assert!(hop_seconds.is_finite() && hop_seconds > 0.0);
        assert!((1..=4).contains(&policy.harmonics));
        Self {
            theta: 0.0,
            hz: seed_hz,
            slope: 0.0,
            accepted_fits: 0,
            rejected_fits: 0,
            boundary_fits: 0,
            last_residual_fraction: [1.0; 2],
            last_fit_seconds: 0.0,
            policy,
            window_seconds: WINDOW_CYCLES / seed_hz,
            hop_seconds,
            previous_t: t,
            samples: VecDeque::new(),
            hops: 0,
            last_supported: None,
            latest: None,
        }
    }

    /// Fixed-hop research contract. Missing observations must be represented
    /// as None at their normal tick, not by skipping timestamps. Invalid input
    /// changes no state. Truth and target/accent values never enter this method.
    pub fn observe(&mut self, t: f64, x: Option<[f64; 2]>) -> bool {
        if !t.is_finite()
            || ((t - self.previous_t) - self.hop_seconds).abs() > 1e-8
            || x.is_some_and(|a| a.iter().any(|v| !v.is_finite()))
        {
            return false;
        }
        let dt = t - self.previous_t;
        let previous_hz = self.hz;
        let extrapolated = self.hz + self.slope * dt;
        if !(F_MIN..=F_MAX).contains(&extrapolated) {
            // Keep a bounded diagnostic trajectory, but never expose the
            // clipped fallback as a supported waveform/clock continuation.
            self.last_supported = None;
            self.latest = None;
            self.slope = 0.0;
        }
        self.hz = extrapolated.clamp(F_MIN, F_MAX);
        self.previous_t = t;
        self.hops += 1;
        if let Some(x) = x {
            self.samples.push_back(Sample { t, x });
        }
        while self
            .samples
            .front()
            .is_some_and(|s| s.t < t - self.window_seconds)
        {
            self.samples.pop_front();
        }

        // Window membership depends only on the observed seed and sample
        // times, never on a candidate rate or slope being scored.
        let enough = self
            .samples
            .front()
            .zip(self.samples.back())
            .is_some_and(|(a, b)| {
                b.t - a.t >= 0.90 * self.window_seconds
                    && self.samples.len() as f64 * dt >= 0.75 * self.window_seconds
                    && t - b.t <= 1.5 * dt
            });
        if self.hops % REFIT_HOPS == 0 && enough {
            let start = std::time::Instant::now();
            let candidate = self.search(t, dt);
            self.last_fit_seconds = start.elapsed().as_secs_f64();
            if let Some(p) = candidate {
                self.last_residual_fraction = p.residual_fraction;
                let rate = p.f_mid + p.slope * (t - p.midpoint);
                let first_rate = p.f_mid + p.slope * (self.samples.front().unwrap().t - p.midpoint);
                let boundary = rate <= F_MIN + 1e-4
                    || rate >= F_MAX - 1e-4
                    || first_rate <= F_MIN + 1e-4
                    || first_rate >= F_MAX - 1e-4
                    || (self.policy.chirp && p.slope.abs() >= SLOPE_MAX - 1e-4);
                self.boundary_fits += usize::from(boundary);
                if !boundary
                    && p.residual_fraction
                        .iter()
                        .all(|&v| v < MAX_RESIDUAL_FRACTION)
                {
                    self.hz = rate;
                    self.slope = p.slope;
                    self.last_supported = Some(t);
                    self.latest = Some(p);
                    self.accepted_fits += 1;
                } else {
                    self.rejected_fits += 1;
                }
            } else {
                self.rejected_fits += 1;
            }
        }
        // The single clock follows its endpoint rates. A new profile never
        // resets theta or removes accumulated phase error by realignment.
        self.theta += TAU * 0.5 * (previous_hz + self.hz) * dt;
        true
    }

    pub fn supported(&self) -> bool {
        self.last_supported
            .is_some_and(|t| self.previous_t - t <= MAX_HOLD_SECONDS)
    }

    pub fn phase_at(&self, seconds: f64) -> Option<f64> {
        if !self.supported()
            || !seconds.is_finite()
            || seconds < 0.0
            || !(F_MIN..=F_MAX).contains(&(self.hz + self.slope * seconds))
        {
            return None;
        }
        Some(self.theta + TAU * (self.hz * seconds + 0.5 * self.slope * seconds * seconds))
    }

    pub fn waveform_forecast(&self, seconds: f64) -> Option<[f64; 2]> {
        self.phase_at(seconds)?;
        let p = self.latest.as_ref()?;
        let tau = self.previous_t + seconds - p.midpoint;
        let phase = TAU * (p.f_mid * tau + 0.5 * p.slope * tau * tau);
        Some(std::array::from_fn(|j| {
            let f = basis(phase * MULTIPLIERS[j], self.policy.harmonics);
            f.iter().zip(&p.beta[j]).map(|(a, b)| a * b).sum()
        }))
    }

    fn search(&self, t: f64, dt: f64) -> Option<Profile> {
        let first = self.samples.front()?.t;
        let midpoint = (first + t) * 0.5;
        let mut f = self.hz - self.slope * (t - midpoint);
        let mut slope = if self.policy.chirp { self.slope } else { 0.0 };
        let mut best = self.profile(f, slope, midpoint, dt);
        let mut df = 0.025;
        let mut ds = if self.policy.chirp { 0.015 } else { 0.0 };
        // Deterministic local profile search. Bounds are declared priors,
        // not truth-informed parameters. Refinement changes neither window
        // membership nor waveform order. This does not prove a global minimum.
        for _ in 0..10 {
            let origin = (f, slope);
            for i in -1..=1 {
                for j in -1..=1 {
                    if !self.policy.chirp && j != 0 {
                        continue;
                    }
                    let test_f = origin.0 + i as f64 * df;
                    let test_s = origin.1 + j as f64 * ds;
                    if let Some(p) = self.profile(test_f, test_s, midpoint, dt) {
                        if best.as_ref().is_none_or(|b| p.cost < b.cost) {
                            f = test_f;
                            slope = test_s;
                            best = Some(p);
                        }
                    }
                }
            }
            df *= 0.5;
            ds *= 0.5;
        }
        best
    }

    fn profile(&self, f_mid: f64, slope: f64, midpoint: f64, dt: f64) -> Option<Profile> {
        if !f_mid.is_finite() || !slope.is_finite() || slope.abs() > SLOPE_MAX {
            return None;
        }
        let a = self.samples.front()?.t - midpoint;
        let b = self.previous_t - midpoint;
        let endpoints = [f_mid + slope * a, f_mid + slope * b];
        if endpoints.iter().any(|f| {
            !(F_MIN..=F_MAX).contains(f) || TAU * f * 4.0 * self.policy.harmonics as f64 * dt >= PI
        }) {
            return None;
        }
        let d = 1 + 2 * self.policy.harmonics;
        let mut betas = [Vec::new(), Vec::new()];
        let mut residual_fraction = [0.0; 2];
        for channel in 0..2 {
            let mut gram = vec![0.0; d * d];
            let mut rhs = vec![0.0; d];
            let (mut sum, mut sum_sq, mut mass) = (0.0, 0.0, 0.0);
            for s in &self.samples {
                let tau = s.t - midpoint;
                let phase = TAU * MULTIPLIERS[channel] * (f_mid * tau + 0.5 * slope * tau * tau);
                let v = basis(phase, self.policy.harmonics);
                let w = (2.0 * (s.t - self.previous_t) / self.window_seconds).exp();
                mass += w;
                sum += w * s.x[channel];
                sum_sq += w * s.x[channel] * s.x[channel];
                for i in 0..d {
                    rhs[i] += w * v[i] * s.x[channel];
                    for j in 0..=i {
                        gram[i * d + j] += w * v[i] * v[j];
                    }
                }
            }
            let beta = solve(&gram, &rhs, d, mass)?;
            // Score the actual unregularized residual; do not use the ridge
            // objective or an in-sample improvement to select chirp vs constant.
            let mut sse = 0.0;
            for s in &self.samples {
                let tau = s.t - midpoint;
                let phase = TAU * MULTIPLIERS[channel] * (f_mid * tau + 0.5 * slope * tau * tau);
                let v = basis(phase, self.policy.harmonics);
                let pred: f64 = v.iter().zip(&beta).map(|(a, b)| a * b).sum();
                let w = (2.0 * (s.t - self.previous_t) / self.window_seconds).exp();
                sse += w * (s.x[channel] - pred).powi(2);
            }
            let centered = sum_sq - sum * sum / mass;
            if centered < mass * 1e-8 {
                return None;
            }
            residual_fraction[channel] = sse / centered;
            betas[channel] = beta;
        }
        Some(Profile {
            f_mid,
            slope,
            midpoint,
            beta: betas,
            residual_fraction,
            cost: residual_fraction.iter().sum(),
        })
    }
}

pub(crate) fn basis(phase: f64, harmonics: usize) -> Vec<f64> {
    let mut out = vec![1.0];
    for k in 1..=harmonics {
        let (s, c) = (k as f64 * phase).sin_cos();
        out.extend([c, s]);
    }
    out
}

pub(crate) fn solve(gram: &[f64], rhs: &[f64], d: usize, mass: f64) -> Option<Vec<f64>> {
    let mut lower = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut v = gram[i * d + j] / mass;
            for k in 0..j {
                v -= lower[i * d + k] * lower[j * d + k];
            }
            if i == j {
                // Rank heuristic on the actual unregularized Gram matrix.
                if !v.is_finite() || v < 1e-6 {
                    return None;
                }
                lower[i * d + j] = v.sqrt();
            } else {
                lower[i * d + j] = v / lower[j * d + j];
            }
        }
    }
    let mut out = vec![0.0; d];
    for i in 0..d {
        let mut v = rhs[i] / mass;
        for j in 0..i {
            v -= lower[i * d + j] * out[j];
        }
        out[i] = v / lower[i * d + i];
    }
    for i in (0..d).rev() {
        let mut v = out[i];
        for j in i + 1..d {
            v -= lower[j * d + i] * out[j];
        }
        out[i] = v / lower[i * d + i];
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}
