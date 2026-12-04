//! Controlled nonlinear-alias experiment using the public Rust analytic bank.
//! Coefficients are inputs from the preserved independent SciPy fixture. The
//! transfer-function calculations below are stationary-tone measurement oracles,
//! not a second streaming filter or a production decimation policy.

#[allow(dead_code)]
#[path = "analytic_band_fixture.rs"]
pub mod band;

use num_complex::Complex64;
use runtime_core::analytic_band::{AnalyticBandConfig, AnalyticKernel};
use runtime_core::analytic_bank::{AnalyticBank, AnalyticBankChannelConfig, AnalyticBankConfig};
use serde::Serialize;
use std::f64::consts::TAU;

pub const ROOT_RATE: u32 = 48_000;
pub const PRE_ROLL_SECONDS: u32 = 64;
pub const SCORE_SECONDS: u32 = 8;
pub const PHYSICAL_BEAT_HZ: f64 = 160.0;
pub const LOWER_HZ: f64 = 920.0;
pub const UPPER_HZ: f64 = 1080.0;
pub const TONE_AMPLITUDE: f64 = 0.5;
pub const LOWER_PHASE: f64 = 0.37;
pub const UPPER_PHASE: f64 = -0.23;
pub const ACOUSTIC_PROFILE: &str = "48000Hz-1000Hz-100Hz";
pub const CHILD_PROFILE: &str = "800Hz-40Hz-10Hz";

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ComplexReadout {
    pub re: f64,
    pub im: f64,
    pub magnitude: f64,
    /// Argument of this complex measurement, not statistical phase confidence.
    pub phase_radians: f64,
}

impl From<Complex64> for ComplexReadout {
    fn from(value: Complex64) -> Self {
        Self {
            re: value.re,
            im: value.im,
            magnitude: value.norm(),
            phase_radians: value.arg(),
        }
    }
}

impl ComplexReadout {
    pub fn complex(self) -> Complex64 {
        Complex64::new(self.re, self.im)
    }
}

#[derive(Debug, Serialize)]
pub struct ParentMeasurement {
    pub first_history_ready_seconds: f64,
    pub scored_samples: usize,
    pub lower_expected: ComplexReadout,
    pub lower_measured: ComplexReadout,
    pub upper_expected: ComplexReadout,
    pub upper_measured: ComplexReadout,
    pub largest_branch_complex_error: f64,
}

#[derive(Debug, Serialize)]
pub struct PowerMeasurement {
    pub expected_dc: f64,
    pub measured_dc: f64,
    pub physical_160hz_positive_branch_prediction: ComplexReadout,
    pub sampled_positive_frequency_hz: f64,
    pub expected_sampled_component: ComplexReadout,
    pub measured_sampled_component: ComplexReadout,
    pub sampled_component_relative_complex_error: f64,
    pub sampled_component_phase_error_radians: f64,
    pub measured_40hz_component: ComplexReadout,
    pub residual_rms_after_dc_and_sampled_component: f64,
    /// Ratio of coherent cosine energies A_40^2/2 and A_physical^2/2.
    /// At 200 Hz, 40 Hz and 160 Hz projections are aliases, not independent
    /// estimates of two physical components. The denominator is the oracle.
    pub energy_at_40hz_relative_to_physical_beat: f64,
}

#[derive(Debug, Serialize)]
pub struct ChildMeasurement {
    pub center_hz: f64,
    pub source_sample_rate: u32,
    pub decimation: u32,
    pub output_rate_hz: f64,
    pub inherited_nominal_pass_half_width_hz: f64,
    pub first_history_ready_seconds: f64,
    pub scored_samples: usize,
    pub expected_component: ComplexReadout,
    /// Remove only the declared mixer origin. Acoustic transfer phase and
    /// negative-image/DC leakage remain in this observed complex coefficient.
    pub measured_origin_aligned_mean: ComplexReadout,
    pub output_rms: f64,
    pub ripple_rms: f64,
    pub rms_relative_to_physical_beat: f64,
    pub relative_complex_error: Option<f64>,
    pub phase_error_radians: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct CaseMeasurement {
    pub name: String,
    pub kernel: String,
    pub parent_sample_rate: u32,
    pub parent_decimation: u32,
    pub parent_decimation_phase: u32,
    pub root_rate_divisible_by_parent_decimation: bool,
    pub acoustic_pass_half_width_hz: f64,
    pub acoustic_stop_edge_hz: f64,
    pub input_offsets_hz: [f64; 2],
    pub input_offsets_are_linear_nyquist_safe: bool,
    pub declared_stop_edge_below_parent_nyquist: bool,
    pub physical_power_beat_hz: f64,
    pub folded_signed_power_beat_hz: f64,
    pub physical_beat_nyquist_margin_hz: f64,
    pub squared_declared_stop_support_nyquist_margin_hz: f64,
    pub child_160hz_admissible: bool,
    pub parent: ParentMeasurement,
    pub power: PowerMeasurement,
    pub children: Vec<ChildMeasurement>,
}

#[derive(Default)]
struct ParentAccumulator {
    first_ready: Option<f64>,
    count: usize,
    lower: Complex64,
    upper: Complex64,
    power_sum: f64,
    power_square_sum: f64,
    power_component: Complex64,
    power_40: Complex64,
}

#[derive(Default)]
struct ChildAccumulator {
    first_ready: Option<f64>,
    count: usize,
    sum: Complex64,
    square_sum: f64,
}

/// Exact stationary transfer function of the supplied coefficients. This does
/// not advance or reconstruct any filter state; the public bank supplies every
/// measured output, including the nonlinear operation and both decimations.
fn response(config: &AnalyticBandConfig, frequency_hz: f64) -> Complex64 {
    let z = Complex64::from_polar(
        1.0,
        -TAU * frequency_hz / f64::from(config.source_sample_rate),
    );
    match &config.kernel {
        AnalyticKernel::Fir { taps } => {
            let mut power = Complex64::new(1.0, 0.0);
            let mut sum = Complex64::new(0.0, 0.0);
            for tap in taps {
                sum += power * tap;
                power *= z;
            }
            sum
        }
        AnalyticKernel::Sos { sections, .. } => {
            sections
                .iter()
                .fold(Complex64::new(1.0, 0.0), |value, section| {
                    value * (section.b[0] + section.b[1] * z + section.b[2] * z * z)
                        / (section.a[0] + section.a[1] * z + section.a[2] * z * z)
                })
        }
    }
}

pub fn input() -> Vec<f64> {
    let count = (PRE_ROLL_SECONDS + SCORE_SECONDS) as usize * ROOT_RATE as usize;
    (0..count)
        .map(|index| {
            let time = index as f64 / f64::from(ROOT_RATE);
            TONE_AMPLITUDE
                * ((TAU * LOWER_HZ * time + LOWER_PHASE).cos()
                    + (TAU * UPPER_HZ * time + UPPER_PHASE).cos())
        })
        .collect()
}

pub fn run_case(
    reference: &band::Reference,
    samples: &[f64],
    kernel: band::KernelChoice,
    parent_rate: u32,
) -> Result<CaseMeasurement, Box<dyn std::error::Error>> {
    assert!(matches!(parent_rate, 200 | 800));
    assert_eq!(ROOT_RATE % parent_rate, 0);
    assert_eq!(
        samples.len(),
        (PRE_ROLL_SECONDS + SCORE_SECONDS) as usize * ROOT_RATE as usize
    );
    let profile = reference.profile(ACOUSTIC_PROFILE);
    let mut acoustic = profile.config(kernel);
    acoustic.decimation = ROOT_RATE / parent_rate;
    acoustic.decimation_phase = 0;
    let mut children = Vec::new();
    for center_hz in [40.0, PHYSICAL_BEAT_HZ] {
        if center_hz >= f64::from(parent_rate) / 2.0 {
            continue;
        }
        let mut child = reference.profile(CHILD_PROFILE).config(kernel);
        // Same digital coefficients and warmup sample count. At 200 Hz this
        // is an exact 1/4 scaling of the prototype's physical lowpass widths,
        // not a claim of matched 10 Hz bandwidth at the two source rates.
        child.source_sample_rate = parent_rate;
        child.center_hz = center_hz;
        child.decimation_phase = 0;
        children.push(child);
    }
    let mut bank = AnalyticBank::new(AnalyticBankConfig {
        source_sample_rate: ROOT_RATE,
        channels: vec![AnalyticBankChannelConfig {
            acoustic: acoustic.clone(),
            modulation: children.clone(),
        }],
    })?;
    let folded = (PHYSICAL_BEAT_HZ + f64::from(parent_rate) / 2.0)
        .rem_euclid(f64::from(parent_rate))
        - f64::from(parent_rate) / 2.0;
    let sampled_positive = folded.abs();
    let mut parent = ParentAccumulator::default();
    let mut child_accumulators: Vec<_> = children
        .iter()
        .map(|_| ChildAccumulator::default())
        .collect();
    for (block, input) in samples.chunks(128).enumerate() {
        let output = bank.ingest(input, ROOT_RATE, (block * 128) as u64)?;
        let channel = &output.channels[0];
        for sample in &channel.acoustic {
            if !sample.history_ready {
                continue;
            }
            let time = sample.source_sample_index as f64 / f64::from(ROOT_RATE);
            parent.first_ready.get_or_insert(time);
            if time < f64::from(PRE_ROLL_SECONDS) {
                continue;
            }
            let value = Complex64::new(sample.re, sample.im);
            let power = value.norm_sqr();
            parent.count += 1;
            parent.lower += value * Complex64::from_polar(1.0, TAU * 80.0 * time);
            parent.upper += value * Complex64::from_polar(1.0, -TAU * 80.0 * time);
            parent.power_sum += power;
            parent.power_square_sum += power * power;
            parent.power_component +=
                power * Complex64::from_polar(1.0, -TAU * sampled_positive * time);
            parent.power_40 += power * Complex64::from_polar(1.0, -TAU * 40.0 * time);
        }
        for ((samples, config), accumulator) in channel
            .modulation
            .iter()
            .zip(&children)
            .zip(&mut child_accumulators)
        {
            for sample in samples {
                if !sample.history_ready {
                    continue;
                }
                let time = sample.source_sample_index as f64 / f64::from(ROOT_RATE);
                accumulator.first_ready.get_or_insert(time);
                if time < f64::from(PRE_ROLL_SECONDS) {
                    continue;
                }
                let origin = sample.phase_origin_source_frame as f64 / f64::from(ROOT_RATE);
                let value = Complex64::new(sample.re, sample.im)
                    * Complex64::from_polar(1.0, -TAU * config.center_hz * origin);
                accumulator.count += 1;
                accumulator.sum += value;
                accumulator.square_sum += value.norm_sqr();
            }
        }
    }
    assert_eq!(parent.count, parent_rate as usize * SCORE_SECONDS as usize);
    let lower =
        TONE_AMPLITUDE * response(&acoustic, -80.0) * Complex64::from_polar(1.0, LOWER_PHASE);
    let upper =
        TONE_AMPLITUDE * response(&acoustic, 80.0) * Complex64::from_polar(1.0, UPPER_PHASE);
    let physical = 2.0 * upper * lower.conj();
    let expected_sampled = if folded < 0.0 {
        physical.conj()
    } else {
        physical
    };
    let expected_dc = lower.norm_sqr() + upper.norm_sqr();
    let count = parent.count as f64;
    let measured_dc = parent.power_sum / count;
    let measured_component = 2.0 * parent.power_component / count;
    let measured_40 = 2.0 * parent.power_40 / count;
    let measured_lower = parent.lower / count;
    let measured_upper = parent.upper / count;
    let child_measurements = children
        .iter()
        .zip(child_accumulators)
        .map(|(config, accumulator)| {
            let expected_count =
                parent_rate as usize / config.decimation as usize * SCORE_SECONDS as usize;
            assert_eq!(accumulator.count, expected_count);
            let mean = accumulator.sum / accumulator.count as f64;
            let mean_square = accumulator.square_sum / accumulator.count as f64;
            let expected = if config.center_hz == sampled_positive {
                expected_sampled * response(config, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            ChildMeasurement {
                center_hz: config.center_hz,
                source_sample_rate: config.source_sample_rate,
                decimation: config.decimation,
                output_rate_hz: f64::from(parent_rate) / f64::from(config.decimation),
                inherited_nominal_pass_half_width_hz: 10.0 * f64::from(parent_rate) / 800.0,
                first_history_ready_seconds: accumulator
                    .first_ready
                    .expect("child must become ready"),
                scored_samples: accumulator.count,
                expected_component: expected.into(),
                measured_origin_aligned_mean: mean.into(),
                output_rms: mean_square.sqrt(),
                ripple_rms: (mean_square - mean.norm_sqr()).max(0.0).sqrt(),
                rms_relative_to_physical_beat: mean_square.sqrt() / physical.norm(),
                relative_complex_error: (expected.norm() > 0.0)
                    .then(|| (mean - expected).norm() / expected.norm()),
                phase_error_radians: (expected.norm() > 0.0)
                    .then(|| (mean * expected.conj()).arg()),
            }
        })
        .collect();
    let nyquist = f64::from(parent_rate) / 2.0;
    Ok(CaseMeasurement {
        name: format!("{}_parent_{}hz", kernel.name(), parent_rate),
        kernel: kernel.name().into(),
        parent_sample_rate: parent_rate,
        parent_decimation: acoustic.decimation,
        parent_decimation_phase: acoustic.decimation_phase,
        root_rate_divisible_by_parent_decimation: ROOT_RATE % acoustic.decimation == 0,
        acoustic_pass_half_width_hz: profile.nominal_half_width_hz,
        acoustic_stop_edge_hz: 1.5 * profile.nominal_half_width_hz,
        input_offsets_hz: [-80.0, 80.0],
        input_offsets_are_linear_nyquist_safe: 80.0 < nyquist,
        declared_stop_edge_below_parent_nyquist: 1.5 * profile.nominal_half_width_hz < nyquist,
        physical_power_beat_hz: PHYSICAL_BEAT_HZ,
        folded_signed_power_beat_hz: folded,
        physical_beat_nyquist_margin_hz: nyquist - PHYSICAL_BEAT_HZ,
        squared_declared_stop_support_nyquist_margin_hz: nyquist
            - 3.0 * profile.nominal_half_width_hz,
        child_160hz_admissible: PHYSICAL_BEAT_HZ < nyquist,
        parent: ParentMeasurement {
            first_history_ready_seconds: parent.first_ready.expect("parent must become ready"),
            scored_samples: parent.count,
            lower_expected: lower.into(),
            lower_measured: measured_lower.into(),
            upper_expected: upper.into(),
            upper_measured: measured_upper.into(),
            largest_branch_complex_error: (lower - measured_lower)
                .norm()
                .max((upper - measured_upper).norm()),
        },
        power: PowerMeasurement {
            expected_dc,
            measured_dc,
            physical_160hz_positive_branch_prediction: physical.into(),
            sampled_positive_frequency_hz: sampled_positive,
            expected_sampled_component: expected_sampled.into(),
            measured_sampled_component: measured_component.into(),
            sampled_component_relative_complex_error: (measured_component - expected_sampled)
                .norm()
                / expected_sampled.norm(),
            sampled_component_phase_error_radians: (measured_component * expected_sampled.conj())
                .arg(),
            measured_40hz_component: measured_40.into(),
            residual_rms_after_dc_and_sampled_component: (parent.power_square_sum / count
                - measured_dc * measured_dc
                - 0.5 * measured_component.norm_sqr())
            .max(0.0)
            .sqrt(),
            energy_at_40hz_relative_to_physical_beat: measured_40.norm_sqr() / physical.norm_sqr(),
        },
        children: child_measurements,
    })
}

pub fn evaluate() -> Result<Vec<CaseMeasurement>, Box<dyn std::error::Error>> {
    let reference = band::reference();
    let samples = input();
    let mut cases = Vec::new();
    for kernel in band::KernelChoice::ALL {
        for parent_rate in [200, 800] {
            cases.push(run_case(&reference, &samples, kernel, parent_rate)?);
        }
    }
    Ok(cases)
}
