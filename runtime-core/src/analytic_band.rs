//! Opt-in, source-clocked analytic-band experiment (issue #109).
//!
//! One pipeline owns mixing, filtering, decimation, transport continuity and
//! validity for both native and WASM callers. It does not feed AnalysisTimebase,
//! CycleBank, model inputs or the production audio graph.
//!
//! For the first source frame `origin` of each continuous segment, the mixer is
//! `2*x[n]*exp(-i*2*pi*center_hz*(n-origin)/source_sample_rate)`. Outputs retain
//! inclusive availability index `n`, where `(n-origin) % D == decimation_phase`.
//! This is deliberately distinct from AnalysisTick's exclusive hop boundary.
//! Absolute u64 source indices never enter floating-point phase arithmetic.
//!
//! FIR history is complete after L actual samples. SOS readiness means only
//! that its explicitly configured warmup has elapsed, not a certified transient
//! error bound. `phase_valid` additionally requires magnitude above a declared
//! floor; neither flag is a statistical confidence estimate. Caller-supplied
//! coefficients are checked for numerical validity/stability, not certified
//! for passband, image rejection, alias rejection or a latency budget.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

pub const ANALYTIC_BAND_VERSION: &str = "analytic-band/1";

/// Coefficients follow scipy.signal's numerator/denominator order in z^-1.
/// Non-unit a[0] is normalized internally; configuration retains supplied data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SosSection {
    pub b: [f64; 3],
    pub a: [f64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AnalyticKernel {
    /// Causal coefficients h[0]..h[L-1]; exact symmetry enables paired taps.
    Fir { taps: Vec<f64> },
    /// Transposed direct-form-II sections; every section must be strictly stable.
    Sos {
        sections: Vec<SosSection>,
        warmup_samples: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalyticBandConfig {
    pub source_sample_rate: u32,
    pub center_hz: f64,
    pub decimation: u32,
    pub decimation_phase: u32,
    pub min_magnitude: f64,
    pub kernel: AnalyticKernel,
}

/// Delay describes the complex low-pass response, not output availability.
/// Even-length symmetric FIRs have a half-integer delay. General FIR and SOS
/// filters must not be assigned a single globally corrected timestamp.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FilterDelay {
    Constant { samples: f64 },
    FrequencyDependent,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnalyticBandSample {
    pub source_sample_index: u64,
    pub stream_epoch: u64,
    pub phase_origin_source_frame: u64,
    pub re: f64,
    pub im: f64,
    pub history_ready: bool,
    pub phase_valid: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnalyticBandDiagnostics {
    pub version: &'static str,
    pub source_sample_rate: u32,
    pub output_sample_rate_hz: f64,
    pub stream_epoch: u64,
    pub phase_origin_source_frame: Option<u64>,
    /// Exclusive end of the last successfully consumed block.
    pub next_source_frame: Option<u64>,
    pub samples_since_reset: u64,
    pub startup_samples: u64,
    pub delay: FilterDelay,
    pub faulted: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnalyticBandError {
    InvalidConfig(&'static str),
    RateMismatch { expected: u32, actual: u32 },
    Overlap { start: u64, expected: u64 },
    NonFiniteInput { source_sample_index: u64 },
    SourceIndexOverflow,
    SampleCountOverflow,
    EpochOverflow,
    AllocationFailed,
    NumericalFailure { source_sample_index: u64 },
    Faulted,
}

impl std::fmt::Display for AnalyticBandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid analytic-band config: {message}"),
            Self::RateMismatch { expected, actual } => write!(
                f,
                "source rate {actual} differs from configured rate {expected}; reconfigure the filter"
            ),
            Self::Overlap { start, expected } => {
                write!(f, "source block starts at {start}, before expected frame {expected}")
            }
            Self::NonFiniteInput { source_sample_index } => {
                write!(f, "non-finite input at source frame {source_sample_index}")
            }
            Self::SourceIndexOverflow => write!(f, "source block's exclusive end exceeds u64"),
            Self::SampleCountOverflow => write!(f, "continuous-segment sample count exceeds u64"),
            Self::EpochOverflow => write!(f, "stream epoch exceeds u64"),
            Self::AllocationFailed => write!(f, "analytic-band buffer allocation failed"),
            Self::NumericalFailure { source_sample_index } => write!(
                f,
                "non-finite filter arithmetic at source frame {source_sample_index}; reset required"
            ),
            Self::Faulted => write!(f, "analytic band is faulted; reset or reconfigure required"),
        }
    }
}

impl std::error::Error for AnalyticBandError {}

struct FirState {
    taps: Vec<f64>,
    history: Vec<Complex64>,
    /// The next slot to overwrite; all access uses lag from the newest sample.
    cursor: usize,
    symmetric: bool,
}

impl FirState {
    fn at_lag(&self, lag: usize) -> Complex64 {
        let newest = if self.cursor == 0 {
            self.history.len() - 1
        } else {
            self.cursor - 1
        };
        let index = if newest >= lag {
            newest - lag
        } else {
            self.history.len() - (lag - newest)
        };
        self.history[index]
    }

    fn process(&mut self, input: Complex64, emit: bool) -> Option<Complex64> {
        self.history[self.cursor] = input;
        self.cursor += 1;
        if self.cursor == self.history.len() {
            self.cursor = 0;
        }
        if !emit {
            return None;
        }
        let mut result = Complex64::new(0.0, 0.0);
        let len = self.taps.len();
        if self.symmetric {
            for k in 0..len / 2 {
                result += (self.at_lag(k) + self.at_lag(len - 1 - k)) * self.taps[k];
            }
            if len % 2 == 1 {
                result += self.at_lag(len / 2) * self.taps[len / 2];
            }
        } else {
            for (k, &tap) in self.taps.iter().enumerate() {
                result += self.at_lag(k) * tap;
            }
        }
        Some(result)
    }
}

struct BiquadState {
    b: [f64; 3],
    a1: f64,
    a2: f64,
    z1: Complex64,
    z2: Complex64,
}

enum KernelState {
    Fir(FirState),
    Sos(Vec<BiquadState>),
}

fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

impl KernelState {
    fn new(kernel: &AnalyticKernel) -> Result<(Self, u64, FilterDelay), AnalyticBandError> {
        let invalid = AnalyticBandError::InvalidConfig;
        match kernel {
            AnalyticKernel::Fir { taps } => {
                if taps.is_empty() || taps.iter().any(|v| !v.is_finite()) {
                    return Err(invalid("FIR taps must be nonempty and finite"));
                }
                let symmetric = taps.iter().eq(taps.iter().rev());
                let mut history = Vec::new();
                history
                    .try_reserve_exact(taps.len())
                    .map_err(|_| AnalyticBandError::AllocationFailed)?;
                history.resize(taps.len(), Complex64::new(0.0, 0.0));
                let delay = if symmetric {
                    FilterDelay::Constant {
                        samples: (taps.len() - 1) as f64 / 2.0,
                    }
                } else {
                    FilterDelay::FrequencyDependent
                };
                Ok((
                    Self::Fir(FirState {
                        taps: taps.clone(),
                        history,
                        cursor: 0,
                        symmetric,
                    }),
                    taps.len() as u64,
                    delay,
                ))
            }
            AnalyticKernel::Sos {
                sections,
                warmup_samples,
            } => {
                if sections.is_empty() || *warmup_samples == 0 {
                    return Err(invalid(
                        "SOS needs at least one section and positive warmup",
                    ));
                }
                let mut states = Vec::new();
                states
                    .try_reserve_exact(sections.len())
                    .map_err(|_| AnalyticBandError::AllocationFailed)?;
                for section in sections {
                    if section.a.iter().chain(&section.b).any(|v| !v.is_finite())
                        || section.a[0] == 0.0
                    {
                        return Err(invalid(
                            "SOS coefficients must be finite, with nonzero a[0]",
                        ));
                    }
                    let b = section.b.map(|v| v / section.a[0]);
                    let a1 = section.a[1] / section.a[0];
                    let a2 = section.a[2] / section.a[0];
                    if b.iter().any(|v| !v.is_finite()) || !a1.is_finite() || !a2.is_finite() {
                        return Err(invalid("normalized SOS coefficients must be finite"));
                    }
                    // Strict Jury stability for a real monic quadratic.
                    if a2.abs() >= 1.0 || 1.0 + a1 + a2 <= 0.0 || 1.0 - a1 + a2 <= 0.0 {
                        return Err(invalid("SOS denominator must be strictly stable"));
                    }
                    states.push(BiquadState {
                        b,
                        a1,
                        a2,
                        z1: Complex64::new(0.0, 0.0),
                        z2: Complex64::new(0.0, 0.0),
                    });
                }
                Ok((
                    Self::Sos(states),
                    u64::from(*warmup_samples),
                    FilterDelay::FrequencyDependent,
                ))
            }
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Fir(state) => {
                state.history.fill(Complex64::new(0.0, 0.0));
                state.cursor = 0;
            }
            Self::Sos(sections) => {
                for section in sections {
                    section.z1 = Complex64::new(0.0, 0.0);
                    section.z2 = Complex64::new(0.0, 0.0);
                }
            }
        }
    }

    /// All SOS samples advance state. FIR evaluates only retained outputs.
    fn process(&mut self, input: Complex64, emit: bool) -> Result<Option<Complex64>, ()> {
        match self {
            Self::Fir(state) => {
                let result = state.process(input, emit);
                if result.is_some_and(|z| !finite(z)) {
                    Err(())
                } else {
                    Ok(result)
                }
            }
            Self::Sos(sections) => {
                let mut value = input;
                for section in sections {
                    let output = value * section.b[0] + section.z1;
                    section.z1 = value * section.b[1] - output * section.a1 + section.z2;
                    section.z2 = value * section.b[2] - output * section.a2;
                    if !finite(output) || !finite(section.z1) || !finite(section.z2) {
                        return Err(());
                    }
                    value = output;
                }
                Ok(emit.then_some(value))
            }
        }
    }
}

/// A single real-input band. Coefficients and rate stay fixed until reconfigure.
///
/// Validation errors are atomic. An arithmetic fault after processing begins
/// instead discards this block's outputs and latches `faulted`; reset/reconfigure
/// is required before any further nonempty input. Block counters are not
/// committed on an arithmetic fault, but a new origin or gap epoch may already
/// be established. The fault flag marks this aborted state explicitly.
pub struct AnalyticBand {
    config: AnalyticBandConfig,
    kernel: KernelState,
    oscillator: Complex64,
    oscillator_step: Complex64,
    stream_epoch: u64,
    origin: Option<u64>,
    next_source_frame: Option<u64>,
    processed: u64,
    startup_samples: u64,
    delay: FilterDelay,
    faulted: bool,
}

impl AnalyticBand {
    pub fn new(config: AnalyticBandConfig) -> Result<Self, AnalyticBandError> {
        let invalid = AnalyticBandError::InvalidConfig;
        if config.source_sample_rate == 0 {
            return Err(invalid("source sample rate must be positive"));
        }
        if !config.center_hz.is_finite()
            || config.center_hz < 0.0
            || config.center_hz >= f64::from(config.source_sample_rate) / 2.0
        {
            return Err(invalid("center must be finite and in [0, source Nyquist)"));
        }
        if config.decimation == 0 || config.decimation_phase >= config.decimation {
            return Err(invalid(
                "decimation must be positive and phase smaller than decimation",
            ));
        }
        if !config.min_magnitude.is_finite() || config.min_magnitude < 0.0 {
            return Err(invalid("minimum magnitude must be finite and nonnegative"));
        }
        let (kernel, startup_samples, delay) = KernelState::new(&config.kernel)?;
        let angle = -TAU * config.center_hz / f64::from(config.source_sample_rate);
        let (sin, cos) = angle.sin_cos();
        Ok(Self {
            config,
            kernel,
            oscillator: Complex64::new(1.0, 0.0),
            oscillator_step: Complex64::new(cos, sin),
            stream_epoch: 0,
            origin: None,
            next_source_frame: None,
            processed: 0,
            startup_samples,
            delay,
            faulted: false,
        })
    }

    pub fn config(&self) -> &AnalyticBandConfig {
        &self.config
    }

    pub fn diagnostics(&self) -> AnalyticBandDiagnostics {
        AnalyticBandDiagnostics {
            version: ANALYTIC_BAND_VERSION,
            source_sample_rate: self.config.source_sample_rate,
            output_sample_rate_hz: f64::from(self.config.source_sample_rate)
                / f64::from(self.config.decimation),
            stream_epoch: self.stream_epoch,
            phase_origin_source_frame: self.origin,
            next_source_frame: self.next_source_frame,
            samples_since_reset: self.processed,
            startup_samples: self.startup_samples,
            delay: self.delay,
            faulted: self.faulted,
        }
    }

    fn clear_segment(&mut self, epoch: u64) {
        self.kernel.clear();
        self.oscillator = Complex64::new(1.0, 0.0);
        self.stream_epoch = epoch;
        self.origin = None;
        self.next_source_frame = None;
        self.processed = 0;
        self.faulted = false;
    }

    /// Declare a discontinuity. The next nonempty block establishes a new origin.
    /// Source-rate changes require reconfigure because coefficients have a rate.
    pub fn reset(&mut self) -> Result<(), AnalyticBandError> {
        let epoch = self
            .stream_epoch
            .checked_add(1)
            .ok_or(AnalyticBandError::EpochOverflow)?;
        self.clear_segment(epoch);
        Ok(())
    }

    /// Validate a complete replacement before replacing state. Success starts
    /// one new epoch; failed configuration leaves the existing stream untouched.
    pub fn reconfigure(&mut self, config: AnalyticBandConfig) -> Result<(), AnalyticBandError> {
        let mut replacement = Self::new(config)?;
        replacement.stream_epoch = self
            .stream_epoch
            .checked_add(1)
            .ok_or(AnalyticBandError::EpochOverflow)?;
        *self = replacement;
        Ok(())
    }

    pub fn ingest(
        &mut self,
        samples: &[f64],
        source_sample_rate: u32,
        source_start_frame: u64,
    ) -> Result<Vec<AnalyticBandSample>, AnalyticBandError> {
        let mut output = Vec::new();
        self.ingest_into(samples, source_sample_rate, source_start_frame, &mut output)?;
        Ok(output)
    }

    /// Append retained samples to a reusable output buffer. Empty input is a
    /// true no-op, including metadata. A gap resets at the first new source
    /// frame; missing audio is never synthesized. All block metadata and input
    /// values are validated before a gap reset or any sample consumption.
    pub fn ingest_into(
        &mut self,
        samples: &[f64],
        source_sample_rate: u32,
        source_start_frame: u64,
        output: &mut Vec<AnalyticBandSample>,
    ) -> Result<(), AnalyticBandError> {
        if samples.is_empty() {
            return Ok(());
        }
        if self.faulted {
            return Err(AnalyticBandError::Faulted);
        }
        if source_sample_rate != self.config.source_sample_rate {
            return Err(AnalyticBandError::RateMismatch {
                expected: self.config.source_sample_rate,
                actual: source_sample_rate,
            });
        }
        let count =
            u64::try_from(samples.len()).map_err(|_| AnalyticBandError::SourceIndexOverflow)?;
        let end = source_start_frame
            .checked_add(count)
            .ok_or(AnalyticBandError::SourceIndexOverflow)?;
        let gap = match self.next_source_frame {
            Some(expected) if source_start_frame < expected => {
                return Err(AnalyticBandError::Overlap {
                    start: source_start_frame,
                    expected,
                });
            }
            Some(expected) => source_start_frame > expected,
            None => false,
        };
        let start_count = if gap { 0 } else { self.processed };
        let total = start_count
            .checked_add(count)
            .ok_or(AnalyticBandError::SampleCountOverflow)?;
        let epoch = if gap {
            self.stream_epoch
                .checked_add(1)
                .ok_or(AnalyticBandError::EpochOverflow)?
        } else {
            self.stream_epoch
        };
        if let Some(offset) = samples.iter().position(|x| !x.is_finite()) {
            return Err(AnalyticBandError::NonFiniteInput {
                source_sample_index: source_start_frame + offset as u64,
            });
        }
        let divisor = u64::from(self.config.decimation);
        let max_outputs = count / divisor + u64::from(count % divisor != 0);
        output
            .try_reserve(max_outputs as usize)
            .map_err(|_| AnalyticBandError::AllocationFailed)?;
        let original_output_len = output.len();
        if gap {
            self.clear_segment(epoch);
        }
        let origin = *self.origin.get_or_insert(source_start_frame);
        let phase = u64::from(self.config.decimation_phase);
        for (offset, &input) in samples.iter().enumerate() {
            let relative = start_count + offset as u64;
            let source_index = source_start_frame + offset as u64;
            let emit = relative % divisor == phase;
            let mixed = self.oscillator * (2.0 * input);
            let filtered = if finite(mixed) {
                self.kernel.process(mixed, emit)
            } else {
                Err(())
            };
            let value = match filtered {
                Ok(value) => value,
                Err(()) => {
                    self.faulted = true;
                    self.kernel.clear();
                    output.truncate(original_output_len);
                    return Err(AnalyticBandError::NumericalFailure {
                        source_sample_index: source_index,
                    });
                }
            };
            if let Some(value) = value {
                let history_ready = relative + 1 >= self.startup_samples;
                output.push(AnalyticBandSample {
                    source_sample_index: source_index,
                    stream_epoch: self.stream_epoch,
                    phase_origin_source_frame: origin,
                    re: value.re,
                    im: value.im,
                    history_ready,
                    phase_valid: history_ready && value.norm() > self.config.min_magnitude,
                });
            }
            self.oscillator *= self.oscillator_step;
            // Sample-count based, so renormalization does not depend on chunks.
            if (relative + 1) % 4096 == 0 {
                self.oscillator /= self.oscillator.norm();
            }
        }
        self.processed = total;
        self.next_source_frame = Some(end);
        Ok(())
    }
}
