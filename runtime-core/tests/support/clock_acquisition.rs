//! Research-only acquisition of a clock conditional on supplied 3:4 channel roles.
//!
//! The rate interval and waveform order are declared priors. A bounded profile
//! search uses a fixed historical window, then a frozen model must predict a
//! later block of observations before a seed is published. Alternative harmonic
//! explanations with a distinct common rate cause abstention, not an arbitrary
//! choice of fundamental. Neither truth nor an accent/forecast target enters.

use super::joint_cycle_clock::{basis, solve};
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

const ROLES: [f64; 2] = [3.0, 4.0];
const HARMONICS: usize = 4;
const F_MIN: f64 = 0.45;
const F_MAX: f64 = 0.85;
const SLOPE_MAX: f64 = 0.06;
const TRAIN_SECONDS: f64 = 4.0;
const VALIDATE_SECONDS: f64 = 0.75;
const ATTEMPT_SECONDS: f64 = 1.0;
const TRAIN_MAX: f64 = 0.20;
const VALIDATION_MAX: f64 = 0.30;
const DISTINCT_RATE_HZ: f64 = 0.04;
const AMBIGUITY_GAP: f64 = 0.04;

#[derive(Clone, Copy)]
struct Sample {
    t: f64,
    x: [f64; 2],
}

#[derive(Clone)]
struct Model {
    f_mid: f64,
    slope: f64,
    midpoint: f64,
    beta: [Vec<f64>; 2],
    variance: [f64; 2],
    residual: [f64; 2],
    cost: f64,
}

impl Model {
    fn hz_at(&self, t: f64) -> f64 {
        self.f_mid + self.slope * (t - self.midpoint)
    }

    fn predict(&self, t: f64) -> [f64; 2] {
        let tau = t - self.midpoint;
        let phase = TAU * (self.f_mid * tau + 0.5 * self.slope * tau * tau);
        std::array::from_fn(|j| {
            basis(ROLES[j] * phase, HARMONICS)
                .iter()
                .zip(&self.beta[j])
                .map(|(a, b)| a * b)
                .sum()
        })
    }
}

#[derive(Clone)]
struct Pending {
    model: Model,
    training_end: f64,
    sse: [f64; 2],
    count: usize,
    alternate_hz: Option<f64>,
    alternate_cost: Option<f64>,
}

/// A validated local rate at `time`, not a uniquely identified physical meter.
#[derive(Clone, Copy, Debug)]
pub struct AcquiredSeed {
    pub time: f64,
    pub hz: f64,
    pub slope: f64,
    pub train_residual_fraction: [f64; 2],
    pub validation_residual_fraction: [f64; 2],
    pub alternate_hz: Option<f64>,
    pub alternate_cost: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct AcquisitionAttempt {
    pub time: f64,
    pub best_hz: Option<f64>,
    pub best_cost: Option<f64>,
    pub alternate_hz: Option<f64>,
    pub alternate_cost: Option<f64>,
    pub ambiguous: bool,
    pub entered_validation: bool,
}

#[derive(Clone)]
pub struct ClockAcquisition {
    hop: f64,
    start_t: f64,
    previous_t: f64,
    last_attempt: f64,
    samples: VecDeque<Sample>,
    pending: Option<Pending>,
    acquired: Option<AcquiredSeed>,
    pub attempts: Vec<AcquisitionAttempt>,
    pub validation_rejections: usize,
}

impl ClockAcquisition {
    pub fn new(t: f64, hop_seconds: f64) -> Self {
        assert!(t.is_finite() && hop_seconds.is_finite() && hop_seconds > 0.0);
        Self {
            hop: hop_seconds,
            start_t: t,
            previous_t: t,
            last_attempt: t - ATTEMPT_SECONDS,
            samples: VecDeque::new(),
            pending: None,
            acquired: None,
            attempts: Vec::new(),
            validation_rejections: 0,
        }
    }

    pub fn acquired(&self) -> Option<AcquiredSeed> {
        self.acquired
    }

    /// Invalid cadence or nonfinite data changes no state. Missing evidence must
    /// arrive as None on its normal tick. A successful seed is latched; ongoing
    /// support/reacquisition belongs to the continuation estimator, not this unit.
    pub fn observe(&mut self, t: f64, x: Option<[f64; 2]>) -> bool {
        if !t.is_finite()
            || ((t - self.previous_t) - self.hop).abs() > 1e-8
            || x.is_some_and(|a| a.iter().any(|v| !v.is_finite()))
        {
            return false;
        }
        self.previous_t = t;
        if self.acquired.is_some() {
            return true;
        }

        // Score the frozen candidate before this observation can enter a fit.
        if let Some(p) = self.pending.as_mut() {
            if let Some(x) = x {
                let predicted = p.model.predict(t);
                for j in 0..2 {
                    p.sse[j] += (x[j] - predicted[j]).powi(2);
                }
                p.count += 1;
            }
            if t - p.training_end >= VALIDATE_SECONDS {
                let p = self.pending.take().unwrap();
                let residual = std::array::from_fn(|j| {
                    p.sse[j] / (p.count.max(1) as f64 * p.model.variance[j])
                });
                let hz = p.model.hz_at(t);
                if p.count as f64 * self.hop >= 0.90 * VALIDATE_SECONDS
                    && residual.iter().all(|r| *r < VALIDATION_MAX)
                    && hz > F_MIN + 1e-4
                    && hz < F_MAX - 1e-4
                {
                    self.acquired = Some(AcquiredSeed {
                        time: t,
                        hz,
                        slope: p.model.slope,
                        train_residual_fraction: p.model.residual,
                        validation_residual_fraction: residual,
                        alternate_hz: p.alternate_hz,
                        alternate_cost: p.alternate_cost,
                    });
                } else {
                    self.validation_rejections += 1;
                }
            }
        }
        if self.acquired.is_some() {
            return true;
        }
        if let Some(x) = x {
            self.samples.push_back(Sample { t, x });
        }
        while self
            .samples
            .front()
            .is_some_and(|s| s.t < t - TRAIN_SECONDS)
        {
            self.samples.pop_front();
        }
        let enough = self
            .samples
            .front()
            .zip(self.samples.back())
            .is_some_and(|(a, b)| {
                b.t - a.t >= 0.95 * TRAIN_SECONDS
                    && self.samples.len() as f64 * self.hop >= 0.90 * TRAIN_SECONDS
                    && t - b.t <= 1.5 * self.hop
            });
        if self.pending.is_none()
            && t - self.start_t >= TRAIN_SECONDS
            && t - self.last_attempt >= ATTEMPT_SECONDS
            && enough
        {
            self.last_attempt = t;
            let candidates = self.search(t);
            let best = candidates.first();
            let alternative = best.and_then(|best| {
                candidates.iter().skip(1).find(|p| {
                    (p.hz_at(t) - best.hz_at(t)).abs() >= DISTINCT_RATE_HZ
                        && p.residual.iter().all(|v| *v < TRAIN_MAX)
                })
            });
            let ambiguous = best.zip(alternative).is_some_and(|(a, b)| {
                b.residual.iter().all(|v| *v < TRAIN_MAX) && b.cost - a.cost < AMBIGUITY_GAP
            });
            let admissible = best.is_some_and(|p| {
                let first_hz = p.hz_at(self.samples.front().unwrap().t);
                p.residual.iter().all(|v| *v < TRAIN_MAX)
                    && first_hz > F_MIN + 1e-4
                    && first_hz < F_MAX - 1e-4
                    && p.hz_at(t) > F_MIN + 1e-4
                    && p.hz_at(t) < F_MAX - 1e-4
                    && p.slope.abs() < SLOPE_MAX - 1e-4
            });
            self.attempts.push(AcquisitionAttempt {
                time: t,
                best_hz: best.map(|p| p.hz_at(t)),
                best_cost: best.map(|p| p.cost),
                alternate_hz: alternative.map(|p| p.hz_at(t)),
                alternate_cost: alternative.map(|p| p.cost),
                ambiguous,
                entered_validation: admissible && !ambiguous,
            });
            if admissible && !ambiguous {
                self.pending = Some(Pending {
                    model: best.unwrap().clone(),
                    training_end: t,
                    sse: [0.0; 2],
                    count: 0,
                    alternate_hz: alternative.map(|p| p.hz_at(t)),
                    alternate_cost: alternative.map(|p| p.cost),
                });
            }
        }
        true
    }

    fn search(&self, t: f64) -> Vec<Model> {
        let Some(first) = self.samples.front() else {
            return Vec::new();
        };
        let midpoint = 0.5 * (first.t + t);
        // Profile the entire declared frequency band, not the neighborhood of
        // the strongest CycleBank nomination. Search resolution is a numerical
        // setting; no particular target rate is supplied.
        let grid: Vec<Option<Model>> = (0..=40)
            .map(|i| {
                let f = F_MIN + i as f64 * 0.01;
                (-6..=6)
                    .filter_map(|j| self.profile(f, j as f64 * 0.01, midpoint))
                    .min_by(|a, b| a.cost.total_cmp(&b.cost))
            })
            .collect();
        let mut refined = Vec::new();
        for (i, candidate) in grid.iter().enumerate() {
            let Some(candidate) = candidate else { continue };
            let neighbor_better = (i > 0
                && grid[i - 1]
                    .as_ref()
                    .is_some_and(|p| p.cost < candidate.cost))
                || (i + 1 < grid.len()
                    && grid[i + 1]
                        .as_ref()
                        .is_some_and(|p| p.cost < candidate.cost));
            if neighbor_better {
                continue;
            }
            let mut best = candidate.clone();
            let (mut df, mut ds) = (0.01, 0.01);
            for _ in 0..10 {
                let origin = (best.f_mid, best.slope);
                for fi in -1..=1 {
                    for si in -1..=1 {
                        if let Some(p) = self.profile(
                            origin.0 + fi as f64 * df,
                            origin.1 + si as f64 * ds,
                            midpoint,
                        ) {
                            if p.cost < best.cost {
                                best = p;
                            }
                        }
                    }
                }
                df *= 0.5;
                ds *= 0.5;
            }
            refined.push(best);
        }
        refined.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        refined
    }

    fn profile(&self, f_mid: f64, slope: f64, midpoint: f64) -> Option<Model> {
        if !slope.is_finite() || slope.abs() > SLOPE_MAX {
            return None;
        }
        let a = self.samples.front()?.t - midpoint;
        let b = self.previous_t - midpoint;
        if [f_mid + slope * a, f_mid + slope * b].iter().any(|f| {
            !(F_MIN..=F_MAX).contains(f) || TAU * f * ROLES[1] * HARMONICS as f64 * self.hop >= PI
        }) {
            return None;
        }
        let d = 1 + 2 * HARMONICS;
        let mut model = Model {
            f_mid,
            slope,
            midpoint,
            beta: [Vec::new(), Vec::new()],
            variance: [0.0; 2],
            residual: [0.0; 2],
            cost: 0.0,
        };
        let mass = self.samples.len() as f64;
        for j in 0..2 {
            let mut gram = vec![0.0; d * d];
            let mut rhs = vec![0.0; d];
            let (mut sum, mut sum_sq) = (0.0, 0.0);
            for s in &self.samples {
                let tau = s.t - midpoint;
                let phase = TAU * ROLES[j] * (f_mid * tau + 0.5 * slope * tau * tau);
                let v = basis(phase, HARMONICS);
                sum += s.x[j];
                sum_sq += s.x[j] * s.x[j];
                for row in 0..d {
                    rhs[row] += v[row] * s.x[j];
                    for col in 0..=row {
                        gram[row * d + col] += v[row] * v[col];
                    }
                }
            }
            model.variance[j] = sum_sq / mass - (sum / mass).powi(2);
            if model.variance[j] < 1e-8 {
                return None;
            }
            model.beta[j] = solve(&gram, &rhs, d, mass)?;
            let mut sse = 0.0;
            for s in &self.samples {
                let tau = s.t - midpoint;
                let phase = TAU * ROLES[j] * (f_mid * tau + 0.5 * slope * tau * tau);
                let pred: f64 = basis(phase, HARMONICS)
                    .iter()
                    .zip(&model.beta[j])
                    .map(|(a, b)| a * b)
                    .sum();
                sse += (s.x[j] - pred).powi(2);
            }
            model.residual[j] = sse / (mass * model.variance[j]);
        }
        model.cost = model.residual.iter().sum();
        Some(model)
    }
}
