//! Opt-in causal phase-harmonic measurements on aligned analytic-band outputs.
//!
//! Band coefficients are demodulated. Restore each configured center-frequency
//! rotation on the root clock before comparing phases. This restores the carrier
//! gauge, NOT the filter's transfer phase or an estimated input/event phase.
//! The caller must supply samples at the same root position, with a documented
//! common stride and suitable spectral isolation. The stride must resolve the
//! multiplied phase bandwidth, not just each input's baseband bandwidth.
//! There is no interpolation,
//! alias correction, ratio search, musical coupling or consonance classifier.

use crate::analytic_band::AnalyticBandSample;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f64::consts::TAU;

pub const PHASE_HARMONIC_VERSION: &str = "phase-harmonic/1";
pub const MAX_PHASE_HARMONIC_ORDER: u32 = 32;
pub const MAX_PHASE_HARMONIC_WINDOW: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhaseHarmonicError {
    InvalidConfig(&'static str),
    UnalignedSamples,
    InvalidSample(&'static str),
    NonmonotonicSample,
}

impl std::fmt::Display for PhaseHarmonicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(reason) => write!(f, "invalid phase-harmonic config: {reason}"),
            Self::UnalignedSamples => write!(f, "phase samples must share a root frame and epoch"),
            Self::InvalidSample(reason) => write!(f, "invalid phase sample: {reason}"),
            Self::NonmonotonicSample => {
                write!(f, "phase sample positions must increase within an epoch")
            }
        }
    }
}

impl std::error::Error for PhaseHarmonicError {}

/// H_k(z) = |z| exp(i k arg z), including H_k(0) = 0.
/// Orders are deliberately bounded for this experimental low-order API.
pub fn phase_harmonic(value: Complex64, order: i32) -> Result<Complex64, PhaseHarmonicError> {
    if order.unsigned_abs() > MAX_PHASE_HARMONIC_ORDER {
        return Err(PhaseHarmonicError::InvalidConfig(
            "phase order exceeds supported bound",
        ));
    }
    let amplitude = value.re.hypot(value.im);
    if !value.re.is_finite() || !value.im.is_finite() || !amplitude.is_finite() {
        return Err(PhaseHarmonicError::InvalidSample(
            "coefficient and magnitude must be finite",
        ));
    }
    if amplitude == 0.0 {
        return Ok(Complex64::new(0.0, 0.0));
    }
    let phase = f64::from(order) * value.arg();
    let result = Complex64::from_polar(amplitude, phase);
    if !result.re.hypot(result.im).is_finite() {
        return Err(PhaseHarmonicError::InvalidSample(
            "phase-harmonic rotation overflows magnitude",
        ));
    }
    Ok(result)
}

// Multiply a fractional turn increment by an integer without converting the
// absolute frame or a large frame difference to f64. The increment is still a
// binary64 approximation of center_hz / sample_rate. This does not promise
// exact agreement with infinitely long recursively accumulated oscillators.
fn integer_turns(mut increment: f64, mut frames: u64) -> f64 {
    let mut turns = 0.0;
    while frames != 0 {
        if frames & 1 != 0 {
            turns = (turns + increment).rem_euclid(1.0);
        }
        increment = (2.0 * increment).rem_euclid(1.0);
        frames >>= 1;
    }
    turns
}

fn check_carrier(center_hz: f64, root_sample_rate: u32) -> Result<(), PhaseHarmonicError> {
    if root_sample_rate == 0
        || !center_hz.is_finite()
        || center_hz < 0.0
        || center_hz >= f64::from(root_sample_rate) / 2.0
    {
        return Err(PhaseHarmonicError::InvalidConfig(
            "carrier must be finite and below positive root Nyquist",
        ));
    }
    Ok(())
}

fn check_sample(sample: &AnalyticBandSample) -> Result<(), PhaseHarmonicError> {
    if sample.source_sample_index < sample.phase_origin_source_frame {
        return Err(PhaseHarmonicError::InvalidSample(
            "frame precedes phase origin",
        ));
    }
    if !sample.re.is_finite() || !sample.im.is_finite() || !sample.re.hypot(sample.im).is_finite() {
        return Err(PhaseHarmonicError::InvalidSample(
            "coefficient and magnitude must be finite",
        ));
    }
    if sample.phase_valid && !sample.history_ready {
        return Err(PhaseHarmonicError::InvalidSample(
            "phase validity requires ready history",
        ));
    }
    Ok(())
}

/// Rotate a baseband coefficient back into its configured carrier gauge.
/// `root_sample_rate` is the PCM rate, including for bank modulation children
/// whose published indices have already been mapped to that root clock.
/// Absence of usable phase returns None, never a fabricated zero phase.
pub fn carrier_restored_coefficient(
    sample: &AnalyticBandSample,
    center_hz: f64,
    root_sample_rate: u32,
) -> Result<Option<Complex64>, PhaseHarmonicError> {
    check_carrier(center_hz, root_sample_rate)?;
    check_sample(sample)?;
    if !sample.phase_valid || sample.re.hypot(sample.im) == 0.0 {
        return Ok(None);
    }
    let frames = sample.source_sample_index - sample.phase_origin_source_frame;
    let phase = TAU * integer_turns(center_hz / f64::from(root_sample_rate), frames);
    let restored = Complex64::new(sample.re, sample.im) * Complex64::from_polar(1.0, phase);
    if !restored.re.is_finite()
        || !restored.im.is_finite()
        || !restored.re.hypot(restored.im).is_finite()
    {
        return Err(PhaseHarmonicError::InvalidSample(
            "carrier restoration overflow",
        ));
    }
    Ok(Some(restored))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseHarmonicConfig {
    pub root_sample_rate: u32,
    pub first_center_hz: f64,
    pub second_center_hz: f64,
    /// Generalized phase is first_order * phase_1 - second_order * phase_2.
    pub first_order: u32,
    pub second_order: u32,
    /// Count of consecutive aligned valid pairs, not root PCM frames.
    pub window_observations: usize,
    pub expected_step_frames: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct NormalizedPhaseMoment {
    pub re: f64,
    pub im: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PhaseHarmonicObservation {
    pub version: &'static str,
    /// Inclusive availability frame inherited from the input coefficients.
    /// This is not a filter-delay-corrected event timestamp or host delivery.
    pub source_sample_index: u64,
    pub stream_epoch: u64,
    pub support_start_source_frame: Option<u64>,
    pub valid_pairs: usize,
    pub history_ready: bool,
    /// Uncentered, amplitude-weighted normalized complex cross-moment.
    /// Magnitude reflects both phase consistency and envelope alignment.
    /// It is not a confidence/probability score or a pure phase-only measure.
    pub moment: Option<NormalizedPhaseMoment>,
}

struct Pair {
    source_frame: u64,
    first_amplitude: f64,
    second_amplitude: f64,
    relative_phase: Complex64,
}

/// Bounded causal rectangular-window experiment. Missing/invalid phase, a gap,
/// a changed origin or a changed epoch clears support; no missing pair is filled.
/// Recomputing scaled sums costs O(window_observations) per accepted pair and
/// avoids accumulated subtraction error and overflow of raw squared amplitudes.
pub struct PhaseHarmonicAnalyzer {
    config: PhaseHarmonicConfig,
    pairs: VecDeque<Pair>,
    last_identity: Option<(u64, u64, u64, u64)>,
}

impl PhaseHarmonicAnalyzer {
    pub fn new(config: PhaseHarmonicConfig) -> Result<Self, PhaseHarmonicError> {
        check_carrier(config.first_center_hz, config.root_sample_rate)?;
        check_carrier(config.second_center_hz, config.root_sample_rate)?;
        if !(1..=MAX_PHASE_HARMONIC_ORDER).contains(&config.first_order)
            || !(1..=MAX_PHASE_HARMONIC_ORDER).contains(&config.second_order)
        {
            return Err(PhaseHarmonicError::InvalidConfig(
                "both phase orders must be in 1..=32",
            ));
        }
        if !(1..=MAX_PHASE_HARMONIC_WINDOW).contains(&config.window_observations)
            || config.expected_step_frames == 0
        {
            return Err(PhaseHarmonicError::InvalidConfig(
                "positive stride and a window in 1..=4096 are required",
            ));
        }
        let center_detuning = f64::from(config.first_order) * config.first_center_hz
            - f64::from(config.second_order) * config.second_center_hz;
        let pair_nyquist =
            f64::from(config.root_sample_rate) / (2.0 * config.expected_step_frames as f64);
        if center_detuning.abs() >= pair_nyquist {
            return Err(PhaseHarmonicError::InvalidConfig(
                "configured carrier relation reaches common-stride Nyquist; use a finer stride",
            ));
        }
        Ok(Self {
            config,
            pairs: VecDeque::new(),
            last_identity: None,
        })
    }

    pub fn config(&self) -> &PhaseHarmonicConfig {
        &self.config
    }

    pub fn reset(&mut self) {
        self.pairs.clear();
        self.last_identity = None;
    }

    pub fn ingest(
        &mut self,
        first: &AnalyticBandSample,
        second: &AnalyticBandSample,
    ) -> Result<PhaseHarmonicObservation, PhaseHarmonicError> {
        if first.source_sample_index != second.source_sample_index
            || first.stream_epoch != second.stream_epoch
        {
            return Err(PhaseHarmonicError::UnalignedSamples);
        }
        // All input validation happens before changing accumulated support.
        let left = carrier_restored_coefficient(
            first,
            self.config.first_center_hz,
            self.config.root_sample_rate,
        )?;
        let right = carrier_restored_coefficient(
            second,
            self.config.second_center_hz,
            self.config.root_sample_rate,
        )?;
        let identity = (
            first.stream_epoch,
            first.source_sample_index,
            first.phase_origin_source_frame,
            second.phase_origin_source_frame,
        );
        let continuous = if let Some((epoch, frame, left_origin, right_origin)) = self.last_identity
        {
            if epoch == identity.0 && identity.1 <= frame {
                return Err(PhaseHarmonicError::NonmonotonicSample);
            }
            epoch == identity.0
                && identity.1.checked_sub(frame) == Some(self.config.expected_step_frames)
                && left_origin == identity.2
                && right_origin == identity.3
        } else {
            false
        };
        if !continuous {
            self.pairs.clear();
        }
        self.last_identity = Some(identity);
        if let (Some(left), Some(right)) = (left, right) {
            let phase = f64::from(self.config.first_order) * left.arg()
                - f64::from(self.config.second_order) * right.arg();
            if self.pairs.len() == self.config.window_observations {
                self.pairs.pop_front();
            }
            self.pairs.push_back(Pair {
                source_frame: identity.1,
                first_amplitude: left.re.hypot(left.im),
                second_amplitude: right.re.hypot(right.im),
                relative_phase: Complex64::from_polar(1.0, phase),
            });
        } else {
            self.pairs.clear();
        }
        Ok(PhaseHarmonicObservation {
            version: PHASE_HARMONIC_VERSION,
            source_sample_index: identity.1,
            stream_epoch: identity.0,
            support_start_source_frame: self.pairs.front().map(|p| p.source_frame),
            valid_pairs: self.pairs.len(),
            history_ready: self.pairs.len() == self.config.window_observations,
            moment: self.moment(),
        })
    }

    fn moment(&self) -> Option<NormalizedPhaseMoment> {
        if self.pairs.is_empty() {
            return None;
        }
        let first_scale = self
            .pairs
            .iter()
            .map(|p| p.first_amplitude)
            .fold(0.0, f64::max);
        let second_scale = self
            .pairs
            .iter()
            .map(|p| p.second_amplitude)
            .fold(0.0, f64::max);
        let mut cross = Complex64::new(0.0, 0.0);
        let (mut first_power, mut second_power) = (0.0, 0.0);
        for pair in &self.pairs {
            let left = pair.first_amplitude / first_scale;
            let right = pair.second_amplitude / second_scale;
            cross += pair.relative_phase * (left * right);
            first_power += left * left;
            second_power += right * right;
        }
        let denominator = first_power.sqrt() * second_power.sqrt();
        Some(NormalizedPhaseMoment {
            re: cross.re / denominator,
            im: cross.im / denominator,
        })
    }
}
