//! Deterministic fixtures for the second #343 clock investigation.
//! The estimator receives only timestamps and anchor samples. Generating
//! phase/rate, event times, and the independent accent remain evaluator data.

use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub enum Wave {
    Cosine,
    Shape,
    SmoothPulse,
    Rectangular,
    FundamentalJump,
    AmplitudeDc,
    Morph,
    WeakFundamental,
    AbsentFundamental,
    Silence,
    WrongRoles,
    Alias,
}

#[derive(Clone, Copy, Debug)]
pub struct Fixture {
    pub name: &'static str,
    pub wave: Wave,
    pub base_hz: f64,
    pub drift: f64,
    pub step: f64,
    pub event: f64,
    pub noise: f64,
    pub missing: bool,
    pub split: bool,
    pub fast_fm: bool,
}

impl Fixture {
    const fn new(name: &'static str, wave: Wave) -> Self {
        Self {
            name,
            wave,
            base_hz: 0.64,
            drift: 0.0,
            step: 0.0,
            event: 26.0,
            noise: 0.0,
            missing: false,
            split: false,
            fast_fm: false,
        }
    }

    pub fn reference(self, t: f64) -> (f64, f64) {
        let w = TAU * self.base_hz;
        let mut theta = w * t
            + 28.0 * self.drift * (1.0 - (TAU * t / 28.0).cos())
            + TAU * self.step * (t - self.event).max(0.0);
        let mut hz = self.base_hz
            + self.drift * (TAU * t / 28.0).sin()
            + if t >= self.event { self.step } else { 0.0 };
        if self.fast_fm {
            theta += 0.12 * (w * t).sin();
            hz += self.base_hz * 0.12 * (w * t).cos();
        }
        (theta, hz)
    }

    pub fn anchors(self, n: usize, t: f64, theta: f64) -> Option<[f64; 2]> {
        if self.missing && (self.event..self.event + 3.0).contains(&t) {
            return None;
        }
        Some(std::array::from_fn(|j| {
            let mut p = (j as f64 + 3.0) * theta + if j == 0 { 0.2 } else { -0.4 };
            if self.split && j == 1 && t >= self.event {
                p += TAU * 0.31 * (t - self.event);
            }
            let shift = if t >= self.event { 1.6 } else { 0.0 };
            let value = match self.wave {
                Wave::Cosine => 0.5 + 0.4 * p.cos(),
                Wave::Shape => {
                    0.65 + 0.32 * p.cos()
                        + 0.14 * (2.0 * p + shift).cos()
                        + 0.06 * (3.0 * p - shift).sin()
                }
                Wave::SmoothPulse => (5.0 * (p.cos() - 1.0)).exp(),
                Wave::Rectangular => f64::from(p.rem_euclid(TAU) < 0.18 * TAU),
                Wave::FundamentalJump => {
                    0.65 + 0.32 * (p + shift).cos()
                        + 0.14 * (2.0 * p).cos()
                        + 0.06 * (3.0 * p).sin()
                }
                Wave::AmplitudeDc => {
                    let (dc, gain) = if t >= self.event {
                        (0.38, 0.55)
                    } else {
                        (0.65, 1.0)
                    };
                    dc + gain * (0.32 * p.cos() + 0.14 * (2.0 * p).cos() + 0.06 * (3.0 * p).sin())
                }
                Wave::Morph => {
                    let morph = 1.6 * (TAU * t / 13.7).sin();
                    0.65 + 0.32 * p.cos()
                        + 0.14 * (2.0 * p + morph).cos()
                        + 0.06 * (3.0 * p - morph).sin()
                }
                Wave::WeakFundamental => {
                    0.65 + 0.02 * p.cos() + 0.3 * (2.0 * p).cos() + 0.15 * (3.0 * p).sin()
                }
                Wave::AbsentFundamental => 0.65 + 0.3 * (2.0 * p).cos() + 0.15 * (3.0 * p).sin(),
                Wave::Silence => 0.5,
                Wave::WrongRoles => 0.5 + 0.4 * ((if j == 0 { 2.0 } else { 5.0 }) * theta).cos(),
                // Both f=.5 with k=3 and f=.75 with k=2 fit exactly under
                // the declared roles. No unique latent rate is scored here.
                Wave::Alias => 0.5 + 0.4 * (TAU * (if j == 0 { 4.5 } else { 6.0 }) * t).cos(),
            };
            value + self.noise * deterministic_noise(n, j)
        }))
    }

    pub fn score_generating_clock(self) -> bool {
        !matches!(self.wave, Wave::Silence | Wave::WrongRoles | Wave::Alias)
    }
}

// Reproducible broad-band sample noise, independent of estimator state.
fn deterministic_noise(n: usize, j: usize) -> f64 {
    let mut x = (n as u64).wrapping_add(0x9e3779b97f4a7c15_u64.wrapping_mul(j as u64 + 1));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    ((x >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
}

pub fn accent(theta: f64) -> f64 {
    0.8 + 0.24 * theta.cos()
        + 0.12 * (2.0 * theta).sin()
        + 0.18 * (3.0 * theta + 0.2).cos()
        + 0.16 * (4.0 * theta - 0.4).cos()
}

pub const FIXTURES: [Fixture; 22] = [
    Fixture::new("steady_offset_cosines", Wave::Cosine),
    Fixture {
        drift: 0.08,
        ..Fixture::new("tempo_drift", Wave::Cosine)
    },
    Fixture {
        step: 0.08,
        ..Fixture::new("tempo_step", Wave::Cosine)
    },
    Fixture::new("waveform_change", Wave::Shape),
    Fixture::new("smooth_pulses", Wave::SmoothPulse),
    Fixture::new("rectangular_pulses", Wave::Rectangular),
    Fixture {
        missing: true,
        drift: 0.08,
        ..Fixture::new("missing_anchors", Wave::Cosine)
    },
    Fixture {
        split: true,
        drift: 0.08,
        ..Fixture::new("split_relation", Wave::Cosine)
    },
    Fixture {
        fast_fm: true,
        ..Fixture::new("within_cycle_fm_stress", Wave::Cosine)
    },
    Fixture {
        drift: 0.08,
        event: 23.317,
        ..Fixture::new("waveform_change_with_drift", Wave::Shape)
    },
    Fixture {
        base_hz: 0.61,
        step: 0.09,
        event: 24.137,
        ..Fixture::new("waveform_change_with_step", Wave::Shape)
    },
    Fixture::new("continuous_shape_morph", Wave::Morph),
    Fixture {
        noise: 0.03,
        event: 25.173,
        ..Fixture::new("waveform_change_noisy", Wave::Shape)
    },
    Fixture {
        event: 24.517,
        ..Fixture::new("fundamental_phase_change", Wave::FundamentalJump)
    },
    Fixture {
        event: 27.083,
        ..Fixture::new("amplitude_dc_change", Wave::AmplitudeDc)
    },
    Fixture {
        base_hz: 0.53,
        drift: 0.05,
        event: 21.173,
        ..Fixture::new("lower_rate_shape_drift", Wave::Shape)
    },
    Fixture {
        base_hz: 0.76,
        drift: 0.04,
        event: 28.531,
        ..Fixture::new("higher_rate_shape_drift", Wave::Shape)
    },
    Fixture::new("weak_fundamental", Wave::WeakFundamental),
    Fixture::new("absent_fundamental", Wave::AbsentFundamental),
    Fixture::new("constant_anchors", Wave::Silence),
    Fixture::new("wrong_channel_roles", Wave::WrongRoles),
    Fixture::new("exact_harmonic_alias", Wave::Alias),
];
