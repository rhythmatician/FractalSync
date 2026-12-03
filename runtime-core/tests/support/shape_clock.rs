//! Research-only profile clock with a stable fundamental and changing shape.
//!
//! The two supplied channel roles remain 3 and 4. Each channel's fundamental
//! quadratures span the complete historical window. Its DC and harmonics 2..4
//! have separate coefficients in fixed equal-time blocks. This is a declared
//! stable-fundamental convention, not an identification theorem for arbitrary
//! changing waveforms. The blocks never depend on candidate phase or rate.

use super::joint_cycle_clock::solve;
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

const F_MIN: f64 = 0.45;
const F_MAX: f64 = 0.85;
const SLOPE_MAX: f64 = 0.06;
const MIN_FUNDAMENTAL_FRACTION: f64 = 0.08;
const MAX_HOLD_SECONDS: f64 = 0.7;
const REFIT_HOPS: usize = 16;
const NUISANCE: usize = 7;

#[derive(Clone, Copy, Debug)]
pub struct ShapePolicy {
    pub blocks: usize,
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
    fundamentals: [[f64; 2]; 2],
    nuisance: [Vec<Vec<f64>>; 2],
    residual_fraction: [f64; 2],
    fundamental_fraction: [f64; 2],
    cost: f64,
}

#[derive(Clone)]
pub struct ShapeClock {
    pub theta: f64,
    pub hz: f64,
    pub slope: f64,
    pub accepted_fits: usize,
    pub rejected_fits: usize,
    pub boundary_fits: usize,
    pub weak_fundamental_fits: usize,
    pub last_residual_fraction: [f64; 2],
    pub last_fundamental_fraction: [f64; 2],
    /// Finite-difference profile-cost curvature at fixed slope, Hz^-2.
    /// Diagnostic only, not a certified information matrix or confidence bound.
    pub last_rate_curvature: f64,
    policy: ShapePolicy,
    carrier: usize,
    window_seconds: f64,
    hop_seconds: f64,
    previous_t: f64,
    samples: VecDeque<Sample>,
    hops: usize,
    last_supported: Option<f64>,
    latest: Option<Profile>,
}

impl ShapeClock {
    pub fn new(t: f64, seed_hz: f64, hop_seconds: f64, policy: ShapePolicy) -> Self {
        Self::with_carrier(t, seed_hz, hop_seconds, policy, 1)
    }

    fn with_carrier(
        t: f64,
        seed_hz: f64,
        hop_seconds: f64,
        policy: ShapePolicy,
        carrier: usize,
    ) -> Self {
        assert!(t.is_finite() && (F_MIN..=F_MAX).contains(&seed_hz));
        assert!(hop_seconds.is_finite() && hop_seconds > 0.0);
        assert!((1..=6).contains(&policy.blocks));
        Self {
            theta: 0.0,
            hz: seed_hz,
            slope: 0.0,
            accepted_fits: 0,
            rejected_fits: 0,
            boundary_fits: 0,
            weak_fundamental_fits: 0,
            last_residual_fraction: [1.0; 2],
            last_fundamental_fraction: [0.0; 2],
            last_rate_curvature: 0.0,
            policy,
            carrier,
            window_seconds: 2.0 / seed_hz,
            hop_seconds,
            previous_t: t,
            samples: VecDeque::new(),
            hops: 0,
            last_supported: None,
            latest: None,
        }
    }

    /// Same fixed-hop/missing-data contract as the original profile clock.
    /// No fixture label, transition time, target, or truth enters this API.
    pub fn observe(&mut self, t: f64, x: Option<[f64; 2]>) -> bool {
        if !t.is_finite()
            || ((t - self.previous_t) - self.hop_seconds).abs() > 1e-8
            || x.is_some_and(|a| a.iter().any(|v| !v.is_finite()))
        {
            return false;
        }
        let dt = t - self.previous_t;
        let old_hz = self.hz;
        let extrapolated = self.hz + self.slope * dt;
        if !(F_MIN..=F_MAX).contains(&extrapolated) {
            self.slope = 0.0;
            self.last_supported = None;
            self.latest = None;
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
            if let Some(p) = self.search() {
                self.last_residual_fraction = p.residual_fraction;
                self.last_fundamental_fraction = p.fundamental_fraction;
                let f_now = p.f_mid + p.slope * (t - p.midpoint);
                let f_first = p.f_mid + p.slope * (self.samples.front().unwrap().t - p.midpoint);
                let boundary = f_now <= F_MIN + 1e-4
                    || f_now >= F_MAX - 1e-4
                    || f_first <= F_MIN + 1e-4
                    || f_first >= F_MAX - 1e-4
                    || p.slope.abs() >= SLOPE_MAX - 1e-4;
                let minimum = if self.carrier == 1 {
                    MIN_FUNDAMENTAL_FRACTION
                } else {
                    0.02
                };
                let weak = p.fundamental_fraction.iter().any(|&v| v < minimum);
                self.boundary_fits += usize::from(boundary);
                self.weak_fundamental_fits += usize::from(weak);
                let epsilon = 0.002;
                self.last_rate_curvature = self
                    .profile(p.f_mid - epsilon, p.slope, p.midpoint)
                    .zip(self.profile(p.f_mid + epsilon, p.slope, p.midpoint))
                    .map_or(0.0, |(a, b)| {
                        (a.cost + b.cost - 2.0 * p.cost) / (epsilon * epsilon)
                    });
                if !boundary && !weak && p.residual_fraction.iter().all(|&v| v < 0.15) {
                    self.hz = f_now;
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
        // No fitted coefficient phase is used to reset the accumulated clock.
        self.theta += TAU * 0.5 * (old_hz + self.hz) * dt;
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
        Some(std::array::from_fn(|j| {
            let phase = TAU * (j as f64 + 3.0) * (p.f_mid * tau + 0.5 * p.slope * tau * tau);
            let (s, c) = (self.carrier as f64 * phase).sin_cos();
            let nuisance = nuisance_basis(phase, self.carrier);
            p.fundamentals[j][0] * c
                + p.fundamentals[j][1] * s
                + nuisance
                    .iter()
                    .zip(p.nuisance[j].last().unwrap())
                    .map(|(x, b)| x * b)
                    .sum::<f64>()
        }))
    }

    fn search(&self) -> Option<Profile> {
        let midpoint = (self.samples.front()?.t + self.previous_t) * 0.5;
        let mut f = self.hz - self.slope * (self.previous_t - midpoint);
        let mut slope = self.slope;
        let mut best = self.profile(f, slope, midpoint);
        let (mut df, mut ds) = (0.025, 0.015);
        for _ in 0..10 {
            let origin = (f, slope);
            for i in -1..=1 {
                for j in -1..=1 {
                    let (test_f, test_s) = (origin.0 + i as f64 * df, origin.1 + j as f64 * ds);
                    if let Some(p) = self.profile(test_f, test_s, midpoint) {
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

    fn block(&self, t: f64) -> usize {
        (((t - (self.previous_t - self.window_seconds)) / self.window_seconds
            * self.policy.blocks as f64)
            .floor()
            .max(0.0) as usize)
            .min(self.policy.blocks - 1)
    }

    fn profile(&self, f_mid: f64, slope: f64, midpoint: f64) -> Option<Profile> {
        if !f_mid.is_finite() || !slope.is_finite() || slope.abs() > SLOPE_MAX {
            return None;
        }
        let endpoints =
            [self.samples.front()?.t, self.previous_t].map(|t| f_mid + slope * (t - midpoint));
        if endpoints
            .iter()
            .any(|f| !(F_MIN..=F_MAX).contains(f) || TAU * f * 16.0 * self.hop_seconds >= PI)
        {
            return None;
        }
        let mut fundamentals = [[0.0; 2]; 2];
        let mut nuisance = [Vec::new(), Vec::new()];
        let mut residual_fraction = [0.0; 2];
        let mut fundamental_fraction = [0.0; 2];
        for channel in 0..2 {
            let mut blocks = vec![Block::default(); self.policy.blocks];
            let (mut total, mut sum, mut squares) = (0.0, 0.0, 0.0);
            for sample in &self.samples {
                let tau = sample.t - midpoint;
                let phase = TAU * (channel as f64 + 3.0) * (f_mid * tau + 0.5 * slope * tau * tau);
                let (s, c) = (self.carrier as f64 * phase).sin_cos();
                let z = [c, s];
                let u = nuisance_basis(phase, self.carrier);
                let w = (2.0 * (sample.t - self.previous_t) / self.window_seconds).exp();
                let y = sample.x[channel];
                let b = &mut blocks[self.block(sample.t)];
                b.mass += w;
                total += w;
                sum += w * y;
                squares += w * y * y;
                for i in 0..NUISANCE {
                    b.ru[i] += w * u[i] * y;
                    for j in 0..=i {
                        b.gu[i * NUISANCE + j] += w * u[i] * u[j];
                    }
                    for j in 0..2 {
                        b.cross[i * 2 + j] += w * u[i] * z[j];
                    }
                }
                for i in 0..2 {
                    b.rz[i] += w * z[i] * y;
                    for j in 0..=i {
                        b.gz[i * 2 + j] += w * z[i] * z[j];
                    }
                }
            }
            // Block-arrowhead elimination preserves exactly the unregularized
            // least-squares problem while solving only 7x7 and 2x2 systems.
            let mut gram = [0.0; 4];
            let mut rhs = [0.0; 2];
            let mut eliminated = Vec::new();
            for b in &blocks {
                if b.mass <= 0.0 {
                    return None;
                }
                let inverse_rhs = solve(&b.gu, &b.ru, NUISANCE, b.mass)?;
                let mut inverse_cross = [Vec::new(), Vec::new()];
                for j in 0..2 {
                    let v: Vec<f64> = (0..NUISANCE).map(|i| b.cross[i * 2 + j]).collect();
                    inverse_cross[j] = solve(&b.gu, &v, NUISANCE, b.mass)?;
                }
                for i in 0..2 {
                    rhs[i] += b.rz[i]
                        - (0..NUISANCE)
                            .map(|k| b.cross[k * 2 + i] * inverse_rhs[k])
                            .sum::<f64>();
                    for j in 0..=i {
                        gram[i * 2 + j] += b.gz[i * 2 + j]
                            - (0..NUISANCE)
                                .map(|k| b.cross[k * 2 + i] * inverse_cross[j][k])
                                .sum::<f64>();
                    }
                }
                eliminated.push((inverse_rhs, inverse_cross));
            }
            let beta = solve(&gram, &rhs, 2, total)?;
            fundamentals[channel] = [beta[0], beta[1]];
            nuisance[channel] = eliminated
                .into_iter()
                .map(|(r, c)| {
                    (0..NUISANCE)
                        .map(|k| r[k] - c[0][k] * beta[0] - c[1][k] * beta[1])
                        .collect()
                })
                .collect();
            let mut sse = 0.0;
            for sample in &self.samples {
                let tau = sample.t - midpoint;
                let phase = TAU * (channel as f64 + 3.0) * (f_mid * tau + 0.5 * slope * tau * tau);
                let (s, c) = (self.carrier as f64 * phase).sin_cos();
                let u = nuisance_basis(phase, self.carrier);
                let p = beta[0] * c
                    + beta[1] * s
                    + u.iter()
                        .zip(&nuisance[channel][self.block(sample.t)])
                        .map(|(a, b)| a * b)
                        .sum::<f64>();
                let w = (2.0 * (sample.t - self.previous_t) / self.window_seconds).exp();
                sse += w * (sample.x[channel] - p).powi(2);
            }
            let centered = squares - sum * sum / total;
            if centered < total * 1e-8 {
                return None;
            }
            residual_fraction[channel] = sse / centered;
            // Incremental variance explained by the global fundamental after
            // projecting out all block nuisance columns. An amplitude-only
            // proxy would overstate evidence when those columns nearly cancel.
            fundamental_fraction[channel] = (beta[0] * beta[0] * gram[0]
                + 2.0 * beta[0] * beta[1] * gram[2]
                + beta[1] * beta[1] * gram[3])
                / centered;
        }
        Some(Profile {
            f_mid,
            slope,
            midpoint,
            fundamentals,
            nuisance,
            residual_fraction,
            fundamental_fraction,
            cost: residual_fraction.iter().sum(),
        })
    }
}

#[derive(Clone)]
struct Block {
    mass: f64,
    gu: [f64; NUISANCE * NUISANCE],
    ru: [f64; NUISANCE],
    cross: [f64; NUISANCE * 2],
    gz: [f64; 4],
    rz: [f64; 2],
}
impl Default for Block {
    fn default() -> Self {
        Self {
            mass: 0.0,
            gu: [0.0; NUISANCE * NUISANCE],
            ru: [0.0; NUISANCE],
            cross: [0.0; NUISANCE * 2],
            gz: [0.0; 4],
            rz: [0.0; 2],
        }
    }
}

fn nuisance_basis(phase: f64, carrier: usize) -> [f64; NUISANCE] {
    let mut out = [0.0; NUISANCE];
    out[0] = 1.0;
    let mut index = 1;
    for k in 1..=4 {
        if k == carrier {
            continue;
        }
        let (s, c) = (k as f64 * phase).sin_cos();
        out[index] = c;
        out[index + 1] = s;
        index += 2;
    }
    out
}

/// Rejected exploratory cross-harmonic consensus, retained for reproducibility.
/// It improved the fundamental-only phase-change control but performed worse
/// than both the global and fixed-carrier profiles when harmonics 2 and 3
/// changed in the same direction. Agreement among changing carriers is not
/// independent evidence of a physical clock change. This is not the selected
/// follow-up policy and must not be treated as a production clock.
///
/// Each candidate preserves a different
/// carrier harmonic globally, allowing the other three to change by blocks.
/// The medoid is selected from supported proposals using current and historic
/// rates, rather than synthesizing unrelated median rate/slope coordinates.
/// Carrier 1 retains the 8% incremental-evidence gate; carriers 2..4 use 2%.
/// Exact ties favor the lower carrier index. These are declared heuristics,
/// not an identifiability result. The phase integrates the selected rates and
/// never adopts the independent carrier clocks' phase origins.
#[derive(Clone)]
pub struct ConsensusClock {
    pub theta: f64,
    pub hz: f64,
    pub slope: f64,
    pub selected_carrier: Option<usize>,
    pub carrier_support: [usize; 4],
    pub carrier_selected: [usize; 4],
    clocks: [ShapeClock; 4],
    previous_t: f64,
    window_seconds: f64,
    hop_seconds: f64,
}

impl ConsensusClock {
    pub fn new(t: f64, seed_hz: f64, hop_seconds: f64, policy: ShapePolicy) -> Self {
        Self {
            theta: 0.0,
            hz: seed_hz,
            slope: 0.0,
            selected_carrier: None,
            carrier_support: [0; 4],
            carrier_selected: [0; 4],
            clocks: std::array::from_fn(|i| {
                ShapeClock::with_carrier(t, seed_hz, hop_seconds, policy, i + 1)
            }),
            previous_t: t,
            window_seconds: 2.0 / seed_hz,
            hop_seconds,
        }
    }

    pub fn observe(&mut self, t: f64, x: Option<[f64; 2]>) -> bool {
        if !t.is_finite()
            || ((t - self.previous_t) - self.hop_seconds).abs() > 1e-8
            || x.is_some_and(|a| a.iter().any(|v| !v.is_finite()))
        {
            return false;
        }
        let old = self.hz;
        for (i, c) in self.clocks.iter_mut().enumerate() {
            assert!(c.observe(t, x));
            self.carrier_support[i] += usize::from(c.supported());
        }
        let valid: Vec<usize> = (0..4).filter(|&i| self.clocks[i].supported()).collect();
        self.selected_carrier = valid.iter().copied().min_by(|&a, &b| {
            let cost = |i: usize| -> f64 {
                valid
                    .iter()
                    .map(|&j| {
                        let p = &self.clocks[i];
                        let q = &self.clocks[j];
                        (p.hz - q.hz).abs()
                            + ((p.hz - p.slope * self.window_seconds)
                                - (q.hz - q.slope * self.window_seconds))
                                .abs()
                    })
                    .sum()
            };
            cost(a).total_cmp(&cost(b))
        });
        if let Some(i) = self.selected_carrier {
            self.hz = self.clocks[i].hz;
            self.slope = self.clocks[i].slope;
            self.carrier_selected[i] += 1;
        } else {
            self.slope = 0.0;
        }
        self.theta += TAU * 0.5 * (old + self.hz) * (t - self.previous_t);
        self.previous_t = t;
        true
    }

    pub fn supported(&self) -> bool {
        self.selected_carrier.is_some()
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
        self.clocks[self.selected_carrier?].waveform_forecast(seconds)
    }
}
