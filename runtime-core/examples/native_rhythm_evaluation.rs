//! Reproducible characterization of the shipped native rhythmic source.
//!
//! Run with `--output summary.json --trace trace.jsonl`. Fixture truth is used
//! only to generate PCM and score output. The estimator receives ordinary
//! canonical AnalysisTicks. External mono f32-le PCM can be inspected with
//! `--pcm-f32le audio.f32 --rate 48000`; its ground truth remains unknown.
//! This is an offline reference-availability replay, not a live latency test.

#[path = "support/native_rhythm_metrics.rs"]
mod metrics;

use metrics::{
    evaluate_metrics, stamp_seconds, CaseMetrics, RecoveryCriterion, RecoveryMarker, ScoringTick,
    ScoringWindow, TruthComponent,
};
use runtime_core::controller::{N_FFT, WINDOW_FRAMES};
use runtime_core::cycle_bank::{CycleBankConfig, CYCLE_BANK_VERSION};
use runtime_core::features::{BaseFeature, FEATURE_VERSION};
use runtime_core::musical_observables::{
    recent_temporal_recipe, CanonicalAnalysisObservables, ModeIdentity, MusicalValue,
    ObservationState, Oscillation, SampleStamp, SelectionOutcome, CYCLES_SOURCE,
    MUSICAL_OBSERVABLES_VERSION, RECENT_CYCLES_SOURCE,
};
use runtime_core::project_musical::{
    recipe_identity, CausalRhythmSource, RhythmInspection, RhythmSourceConfig,
    PROJECT_RHYTHM_VERSION,
};
use runtime_core::timebase::{
    cycle_observation_from_tick, AnalysisTick, AnalysisTimebase, ANALYSIS_PIPELINE_VERSION,
    CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE, CYCLE_OBSERVATION_CHANNELS,
};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::f64::consts::TAU;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const GENERATOR_VERSION: &str = "native-rhythm-fixtures/1";
const SUPPORT_GENERATOR_VERSION: &str = "native-rhythm-support-fixtures/1";
const REPORT_VERSION: &str = "native-rhythm-evaluation/2";
const DURATION_SECONDS: f64 = 36.0;
const INGEST_BLOCK_FRAMES: usize = 8192;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Provider {
    #[default]
    Legacy,
    Recent,
}

impl Provider {
    fn source_id(self) -> &'static str {
        match self {
            Self::Legacy => CYCLES_SOURCE,
            Self::Recent => RECENT_CYCLES_SOURCE,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Suite {
    #[default]
    Baseline,
    Support,
}

impl Suite {
    fn fixtures(self) -> &'static [Fixture] {
        match self {
            Self::Baseline => &[
                Fixture::Stationary,
                Fixture::Dual,
                Fixture::Interruption,
                Fixture::Step,
                Fixture::Chirp,
                Fixture::Tone,
                Fixture::Silence,
            ],
            Self::Support => &[
                Fixture::WeakStationary,
                Fixture::ShallowStationary,
                Fixture::SharedCarrierDual,
                Fixture::SlowTailGap,
                Fixture::IsolatedPulse,
                Fixture::IsolatedOnset,
                Fixture::Tone,
            ],
        }
    }
}

#[derive(Clone, Copy)]
enum Fixture {
    Stationary,
    Dual,
    Interruption,
    Step,
    Chirp,
    Tone,
    Silence,
    WeakStationary,
    ShallowStationary,
    SharedCarrierDual,
    SlowTailGap,
    IsolatedPulse,
    IsolatedOnset,
}

impl Fixture {
    fn id(self) -> &'static str {
        match self {
            Self::Stationary => "stationary_2hz",
            Self::Dual => "dual_2_3hz",
            Self::Interruption => "interruption_2hz",
            Self::Step => "tempo_step_2_to_2_7hz",
            Self::Chirp => "smooth_chirp_2_to_3hz",
            Self::Tone => "unmodulated_tone",
            Self::Silence => "silence",
            Self::WeakStationary => "weak_stationary_2hz",
            Self::ShallowStationary => "shallow_stationary_2hz",
            Self::SharedCarrierDual => "shared_carrier_dual_2_3hz_10_to_1",
            Self::SlowTailGap => "slow_0_25hz_tail_gap",
            Self::IsolatedPulse => "isolated_envelope_pulse",
            Self::IsolatedOnset => "isolated_carrier_onset",
        }
    }

    fn duration(self) -> f64 {
        if matches!(self, Self::SlowTailGap) {
            64.0
        } else {
            DURATION_SECONDS
        }
    }

    fn is_support(self) -> bool {
        matches!(
            self,
            Self::WeakStationary
                | Self::ShallowStationary
                | Self::SharedCarrierDual
                | Self::SlowTailGap
                | Self::IsolatedPulse
                | Self::IsolatedOnset
        )
    }

    /// Continuous generator phase, including the inaudible interruption.
    fn clock(self, t: f64) -> (f64, f64) {
        match self {
            Self::Step => (
                TAU * (2.0 * t + 0.7 * (t - 18.0).max(0.0)),
                if t < 18.0 { 2.0 } else { 2.7 },
            ),
            Self::Chirp if (12.0..30.0).contains(&t) => {
                let u = (t - 12.0) / 18.0;
                (
                    TAU * (2.0 * t + 18.0 * (u.powi(3) - 0.5 * u.powi(4))),
                    2.0 + 3.0 * u * u - 2.0 * u.powi(3),
                )
            }
            Self::Chirp if t >= 30.0 => (TAU * (2.0 * t + 9.0 + t - 30.0), 3.0),
            Self::SlowTailGap => (TAU * 0.25 * t, 0.25),
            _ => (TAU * 2.0 * t, 2.0),
        }
    }

    fn sample(self, t: f64) -> f32 {
        let am = |carrier: f64, phase: f64| (0.2 + 0.1 * phase.cos()) * (TAU * carrier * t).cos();
        match self {
            Self::Silence => 0.0,
            Self::Tone => (0.2 * (TAU * 1500.0 * t).cos()) as f32,
            Self::Interruption if (16.0..20.0).contains(&t) => 0.0,
            Self::SlowTailGap if t >= 40.0 => 0.0,
            Self::Dual => (am(220.0, TAU * 2.0 * t) + am(1500.0, TAU * 3.0 * t)) as f32,
            Self::WeakStationary => (0.001 * am(1500.0, TAU * 2.0 * t)) as f32,
            Self::ShallowStationary => {
                ((0.2 + 0.01 * (TAU * 2.0 * t).cos()) * (TAU * 1500.0 * t).cos()) as f32
            }
            Self::SharedCarrierDual => {
                ((0.4 + 0.1 * (TAU * 2.0 * t).cos() + 0.01 * (TAU * 3.0 * t).cos())
                    * (TAU * 1500.0 * t).cos()) as f32
            }
            Self::IsolatedPulse => {
                let pulse = if (12.0..12.5).contains(&t) {
                    (std::f64::consts::PI * (t - 12.0) / 0.5).sin().powi(2)
                } else {
                    0.0
                };
                ((0.2 + 0.1 * pulse) * (TAU * 1500.0 * t).cos()) as f32
            }
            Self::IsolatedOnset => {
                if t < 12.0 {
                    0.0
                } else {
                    (0.2 * (TAU * 1500.0 * t).cos()) as f32
                }
            }
            _ => am(1500.0, self.clock(t).0) as f32,
        }
    }

    fn truth(self, t: f64) -> Vec<TruthComponent> {
        let component = |label: &str, frequency_hz, phase_radians| TruthComponent {
            label: label.into(),
            frequency_hz,
            phase_radians,
        };
        match self {
            Self::Silence | Self::Tone | Self::IsolatedPulse | Self::IsolatedOnset => Vec::new(),
            Self::Interruption if (16.0..20.0).contains(&t) => Vec::new(),
            Self::SlowTailGap if t >= 40.0 => Vec::new(),
            Self::Dual => vec![
                component("am_2hz_at_220hz", 2.0, TAU * 2.0 * t),
                component("am_3hz_at_1500hz", 3.0, TAU * 3.0 * t),
            ],
            Self::SharedCarrierDual => vec![
                component("am_2hz_at_1500hz_depth_0_1", 2.0, TAU * 2.0 * t),
                component("am_3hz_at_1500hz_depth_0_01", 3.0, TAU * 3.0 * t),
            ],
            _ => {
                let (phase, frequency) = self.clock(t);
                vec![component("am_at_1500hz", frequency, phase)]
            }
        }
    }

    fn specification(self) -> Value {
        json!({
            "version": if self.is_support() { SUPPORT_GENERATOR_VERSION } else { GENERATOR_VERSION },
            "fixture": self.id(),
            "rng_seed": null,
            "determinism": "closed-form f64 synthesis cast once to mono f32; no RNG",
            "pcm": "mono f32; no post-normalization; time n/source_rate_hz",
            "carrier_hz": if matches!(self, Self::Dual) { vec![220.0, 1500.0] } else { vec![1500.0] },
            "amplitude_formula": match self {
                Self::WeakStationary => "0.001*(0.2+0.1*cos(2*pi*2*t))*cos(2*pi*1500*t)",
                Self::ShallowStationary => "(0.2+0.01*cos(2*pi*2*t))*cos(2*pi*1500*t)",
                Self::SharedCarrierDual => "(0.4+0.1*cos(2*pi*2*t)+0.01*cos(2*pi*3*t))*cos(2*pi*1500*t); modulation amplitude ratio 10:1 on one carrier",
                Self::SlowTailGap => "(0.2+0.1*cos(2*pi*0.25*t))*cos(2*pi*1500*t) on [0,40); zero PCM on [40,64)",
                Self::IsolatedPulse => "(0.2+0.1*p(t))*cos(2*pi*1500*t); p(t)=sin(pi*(t-12)/0.5)^2 on [12,12.5), otherwise 0; one isolated envelope pulse",
                Self::IsolatedOnset => "zero before 12s; 0.2*cos(2*pi*1500*t) thereafter; one carrier onset",
                _ => "(0.2 + 0.1*cos(modulation_phase))*cos(2*pi*carrier_hz*t); sum for dual; unmodulated tone amplitude 0.2; silence amplitude 0",
            },
            "clock_formula": match self {
                Self::Step => "phase=2*pi*(2*t+0.7*max(t-18,0)); frequency 2 before 18s, 2.7 thereafter",
                Self::Chirp => "2Hz until 12s; u=(t-12)/18, f=2+3*u^2-2*u^3, phase cycles=2*t+18*(u^3-u^4/2) on [12,30); 3Hz thereafter with continuous phase",
                Self::Dual => "independent component phases 2*pi*2*t and 2*pi*3*t, on separate carriers",
                Self::SharedCarrierDual => "independent component phases 2*pi*2*t and 2*pi*3*t in one shared carrier envelope",
                Self::Interruption => "phase=2*pi*2*t; exact zero PCM on [16,20); phase continues internally and resumes without estimator reset; no active truth during zero PCM",
                Self::SlowTailGap => "phase=2*pi*0.25*t before 40s; 10 active periods precede 24s exact-zero tail; no active truth in tail",
                Self::Tone | Self::Silence | Self::IsolatedPulse | Self::IsolatedOnset => "no active periodic amplitude-modulation truth; isolated events do not create a periodic clock",
                Self::Stationary | Self::WeakStationary | Self::ShallowStationary => "phase=2*pi*2*t",
            },
        })
    }
}

#[derive(Clone, Serialize)]
struct CaseSpec {
    case_id: String,
    config: RhythmSourceConfig,
    recovery_markers: Vec<RecoveryMarker>,
}

#[derive(Serialize)]
struct SourceManifest {
    source_id: String,
    source_rate_hz: u32,
    sample_count: usize,
    duration_seconds: f64,
    pcm_sha256: String,
    generator: Value,
    windows: Vec<ScoringWindow>,
    cases: Vec<CaseSpec>,
}

struct InputSource {
    manifest: SourceManifest,
    pcm: Vec<f32>,
    fixture: Option<Fixture>,
}

#[derive(Serialize)]
struct CaseReport {
    case_id: String,
    source_id: String,
    config: RhythmSourceConfig,
    /// None for a diagnostic bank override, which has no native project recipe.
    recipe_identity: Option<String>,
    /// Four-pole low-frequency delay plus reference resampling allowance.
    /// This is not a constant correction for the estimator's phase response.
    reconstruction_delay_seconds: f64,
    reference_resampling_allowance_samples: u64,
    canonical_tick_count: usize,
    eof_available: SampleStamp,
    eof_inspection: RhythmInspection,
    metrics: CaseMetrics,
}

#[derive(Serialize)]
struct Report {
    // Declaration order puts protocol and complete input specifications before
    // measurements in the JSON artifact.
    protocol: Value,
    sources: Vec<SourceManifest>,
    cases: Vec<CaseReport>,
}

#[derive(Serialize)]
struct Candidate {
    identity: ModeIdentity,
    value: Oscillation,
}

#[derive(Serialize)]
struct TraceTick<'a> {
    kind: &'static str,
    case_id: &'a str,
    source_id: &'a str,
    observation: SampleStamp,
    available: SampleStamp,
    observation_time_seconds: f64,
    available_time_seconds: f64,
    selection: &'a SelectionOutcome,
    truth: &'a Option<Vec<TruthComponent>>,
    target: f64,
    executed_value: f64,
    rise_channels: &'a [f64],
    rise_energy: f64,
    canonical_compressed_rms: f64,
    /// Unchanged linear RMS band amplitudes from the canonical FFT tick.
    cycle_envelopes: &'a [f64],
    previous_cycle_envelopes: &'a [f64],
    support_diagnostics: &'a Value,
    candidates: &'a [Candidate],
    missing_mode_count: usize,
}

fn window(label: &str, start_seconds: f64, end_seconds: f64) -> ScoringWindow {
    ScoringWindow {
        label: label.into(),
        start_seconds,
        end_seconds,
    }
}

fn marker(
    label: &str,
    change_time_seconds: f64,
    end_seconds: f64,
    criterion: RecoveryCriterion,
) -> RecoveryMarker {
    RecoveryMarker {
        label: label.into(),
        change_time_seconds,
        end_seconds,
        criterion,
    }
}

fn config(min_hz: f64, max_hz: f64, provider: Provider) -> RhythmSourceConfig {
    let mut config = RhythmSourceConfig::default();
    config.selector.source_id = provider.source_id().into();
    config.selector.min_hz = min_hz;
    config.selector.max_hz = max_hz;
    config
}

fn pcm_sha256(pcm: &[f32]) -> String {
    let mut hash = Sha256::new();
    for sample in pcm {
        hash.update(sample.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn fixture_source(fixture: Fixture, provider: Provider) -> InputSource {
    let rate = CANONICAL_SAMPLE_RATE as u32;
    let duration = fixture.duration();
    let count = (duration * rate as f64) as usize;
    let pcm: Vec<_> = (0..count)
        .map(|n| fixture.sample(n as f64 / rate as f64))
        .collect();
    let mut windows = vec![
        window("whole", 0.0, duration),
        window("calibration_prefix", 6.0, 12.0),
        window("held_out", 12.0, duration),
    ];
    let mut markers = Vec::new();
    if !matches!(
        fixture,
        Fixture::Dual
            | Fixture::SharedCarrierDual
            | Fixture::Tone
            | Fixture::Silence
            | Fixture::IsolatedPulse
            | Fixture::IsolatedOnset
    ) {
        markers.push(marker(
            "initial_acquisition",
            0.0,
            if matches!(fixture, Fixture::SlowTailGap) {
                40.0
            } else {
                12.0
            },
            RecoveryCriterion::FrequencyCorrect,
        ));
    }
    match fixture {
        Fixture::Interruption => {
            windows.extend([
                window("before_gap", 12.0, 16.0),
                window("zero_pcm_gap", 16.0, 20.0),
                window("after_gap", 20.0, 36.0),
            ]);
            markers.extend([
                marker(
                    "persistent_missing_after_cut",
                    16.0,
                    20.0,
                    RecoveryCriterion::MissingSelection,
                ),
                marker(
                    "recovery_after_resume",
                    20.0,
                    36.0,
                    RecoveryCriterion::FrequencyCorrect,
                ),
            ]);
        }
        Fixture::Step => {
            windows.extend([
                window("before_step", 12.0, 18.0),
                window("after_step", 18.0, 36.0),
            ]);
            markers.push(marker(
                "recovery_after_step",
                18.0,
                36.0,
                RecoveryCriterion::FrequencyCorrect,
            ));
        }
        Fixture::Chirp => {
            windows.extend([
                window("changing_frequency", 12.0, 30.0),
                window("settled_final_frequency", 30.0, 36.0),
            ]);
            markers.push(marker(
                "recovery_after_chirp",
                30.0,
                36.0,
                RecoveryCriterion::FrequencyCorrect,
            ));
        }
        Fixture::SlowTailGap => {
            windows.extend([
                window("four_periods_elapsed", 16.0, 40.0),
                window("zero_pcm_tail", 40.0, 64.0),
            ]);
            markers.push(marker(
                "persistent_missing_after_cut",
                40.0,
                64.0,
                RecoveryCriterion::MissingSelection,
            ));
        }
        Fixture::IsolatedPulse => {
            windows.extend([
                window("before_pulse", 6.0, 12.0),
                window("isolated_pulse", 12.0, 12.5),
                window("after_pulse", 12.5, 36.0),
                window("late_after_pulse", 16.0, 36.0),
            ]);
            markers.push(marker(
                "persistent_missing_after_pulse",
                12.5,
                36.0,
                RecoveryCriterion::MissingSelection,
            ));
        }
        Fixture::IsolatedOnset => {
            windows.extend([
                window("before_onset", 0.0, 12.0),
                window("after_onset", 12.0, 36.0),
                window("late_after_onset", 16.0, 36.0),
            ]);
            markers.push(marker(
                "persistent_missing_after_onset",
                12.0,
                36.0,
                RecoveryCriterion::MissingSelection,
            ));
        }
        _ => {}
    }
    let variants = match fixture {
        Fixture::Dual | Fixture::SharedCarrierDual => {
            vec![("low", 1.5, 2.5), ("high", 2.5, 3.5), ("broad", 1.5, 3.5)]
        }
        Fixture::Step | Fixture::Chirp => vec![("broad", 1.5, 3.5)],
        Fixture::SlowTailGap => vec![("narrow", 0.2, 0.3)],
        Fixture::IsolatedPulse | Fixture::IsolatedOnset => vec![("broad", 1.5, 3.5)],
        _ => vec![("narrow", 1.5, 2.5)],
    };
    let cases = variants
        .into_iter()
        .map(|(suffix, min, max)| CaseSpec {
            case_id: format!("{}_{suffix}", fixture.id()),
            config: config(min, max, provider),
            recovery_markers: markers.clone(),
        })
        .collect();
    InputSource {
        manifest: SourceManifest {
            source_id: fixture.id().into(),
            source_rate_hz: rate,
            sample_count: pcm.len(),
            duration_seconds: duration,
            pcm_sha256: pcm_sha256(&pcm),
            generator: fixture.specification(),
            windows,
            cases,
        },
        pcm,
        fixture: Some(fixture),
    }
}

fn analysis_adapter(options: &Options) -> Result<CanonicalAnalysisObservables, String> {
    if let Some(q_cycles) = options.analysis_q {
        CanonicalAnalysisObservables::new(CycleBankConfig {
            q_cycles,
            ..CycleBankConfig::default()
        })
    } else {
        CanonicalAnalysisObservables::for_source(options.provider.source_id())
    }
}

fn protocol(options: &Options) -> Result<Value, String> {
    let adapter = analysis_adapter(options)?;
    let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    Ok(json!({
        "version": REPORT_VERSION,
        "purpose": "controlled characterization of a declared native rhythmic provider or explicitly labeled diagnostic analysis override; no beat/onset claim",
        "suite": if options.pcm.is_some() { json!("external") } else { json!(options.suite) },
        "provider": {
            "profile":options.provider,
            "source_id":options.provider.source_id(),
            "native_recipe_applicable":options.analysis_q.is_none(),
            "diagnostic_analysis_q":options.analysis_q,
            "recipe": if options.analysis_q.is_some() { Value::Null } else if options.provider == Provider::Recent {
                recent_temporal_recipe()
            } else {
                json!({"cycle_bank_version":CYCLE_BANK_VERSION,"cycle_bank_config":adapter.config()})
            },
            "descriptors":adapter.descriptors(),
            "override_meaning":"an explicit --analysis-q changes only the legacy diagnostic bank; it is not a native prepared-source recipe and case recipe_identity is null",
        },
        "versions": {"analysis":ANALYSIS_PIPELINE_VERSION,"features":FEATURE_VERSION,"cycle_bank":CYCLE_BANK_VERSION,"observables":MUSICAL_OBSERVABLES_VERSION,"project_rhythm":PROJECT_RHYTHM_VERSION},
        "source_sha256": {
            "runner": hash(include_bytes!("native_rhythm_evaluation.rs")),
            "scoring": hash(include_bytes!("support/native_rhythm_metrics.rs")),
            "project_musical": hash(include_bytes!("../src/project_musical.rs")),
            "musical_observables": hash(include_bytes!("../src/musical_observables.rs")),
            "temporal_support": hash(include_bytes!("../src/temporal_support.rs")),
            "timebase": hash(include_bytes!("../src/timebase.rs")),
            "cycle_bank": hash(include_bytes!("../src/cycle_bank.rs")),
            "features": hash(include_bytes!("../src/features.rs")),
            "controller": hash(include_bytes!("../src/controller.rs")),
            "cargo_lock": hash(include_bytes!("../../Cargo.lock")),
        },
        "effective_cycle_bank_config": adapter.config(),
        "analysis": {
            "canonical_sample_rate_hz":CANONICAL_SAMPLE_RATE,"hop_samples":CANONICAL_HOP_LENGTH,
            "fft_samples":N_FFT,"feature_window_frames":WINDOW_FRAMES,
            "ingest_block_source_frames":INGEST_BLOCK_FRAMES,"channel_names":CYCLE_OBSERVATION_CHANNELS,
            "availability":"reference replay: hop boundary plus ceil(2*48000/source_rate_hz) canonical samples; not measured host block-delivery latency",
            "eof":"flush only complete canonical hops; release at max(canonical frame count,ceil(source frame count*48000/source rate))+reference allowance",
            "rise_energy":"sum of squared current canonical directional-rise channel values; no reimplementation of the Rust timing transform",
            "cycle_envelopes":"trace includes unchanged current and previous AnalysisTick.cycle_envelopes: eight disjoint full-range linear RMS band amplitudes, including frequency tails; these are not the six rise channels",
            "candidate_scope":"all valid temporal modes published by the selected provider; not range/confidence filtered; modes published as Missing counted separately",
            "canonical_compressed_rms":"unchanged newest BaseFeature::RmsEnergy from features/2; zero equals zero current canonical RMS; this is not an uncompressed linear level",
            "support_diagnostics":"unchanged serializable provider diagnostics for each mode; no benchmark recomputation of fit, amplitude, identifiability, or qualification",
        },
        "calibration": {
            "start_seconds":metrics::CALIBRATION_START_SECONDS,"freeze_seconds":metrics::CALIBRATION_END_SECONDS,
            "minimum_count":metrics::MIN_CALIBRATION_COUNT,"minimum_resultant_length":metrics::MIN_CALIBRATION_RESULTANT,
            "guard_meaning":"resultant threshold rejects numerical circular degeneracy; it is not perceptual confidence",
            "rule":"equal weights per selected canonical hop with exactly one active truth component inside authored selector; observation in [6,12) AND availability<12; pool identities and report their count; freeze once; never refit after a transition",
        },
        "scoring": {
            "phase":"selected oscillation at observation stamp versus original AM phase; raw wrapped difference is descriptive; frozen-prefix residual is a diagnostic phase convention, not onset alignment; no inverse phase from executed scalar",
            "frequency":"score every selected hop with exactly one active truth component in fixed authored range, including wrong-frequency selections; broad two-component case has no arbitrary chosen truth",
            "coverage":"all received observation opportunities in half-open fixed windows; the runner delivers every canonical tick; no missing-packet accounting claim; report missing/ambiguous/invalid and selected counts separately from selected-only errors",
            "delivery_occupancy":"integrate last delivered selection over [available_i,available_(i+1)), clipped to each window; hold a pre-window state into the window; last observation wins at equal delivery times",
            "frequency_correct_relative_tolerance":metrics::CORRECT_FREQUENCY_RELATIVE_TOLERANCE,
            "sustained_observation_seconds":metrics::SUSTAINED_SECONDS,
            "recovery":"consecutive selected canonical hops, >=0.5s observation span, each within 5% of unique truth; identity changes do not reset this frequency-only criterion; observation must be at/after event; report actual confirmation availability separately from run-start; missing loss requires consecutive Missing states, ambiguity does not count",
            "zero_pcm_gap":"truth is empty while PCM is zero; selected occupancy measures residual persistence, not calibrated false-positive probability; do not extend the gap until loss succeeds",
            "controls":"unmodulated tone, silence, isolated envelope pulse and isolated carrier onset carry empty periodic modulation truth; the slow tail has empty truth after 40s; external PCM carries null truth",
            "reconstruction_delay":"4*tau plus reference allowance is a low-frequency reconstruction diagnostic, not a phase correction, onset guarantee, or bounded-support release time",
        },
        "limitations":["synthetic amplitude-modulation fixtures are not real-performance validation","confidence is an uncalibrated deterministic score","no learned model, score follower, perceptual beat reference, or forecasting evaluation","CausalRhythmSource retains O(observations) worker/reference history; no real-time allocation claim"],
    }))
}

struct ActiveCase {
    spec: CaseSpec,
    source: CausalRhythmSource,
    ticks: Vec<ScoringTick>,
}

fn accept_tick(
    tick: &AnalysisTick,
    input: &InputSource,
    allowance: u64,
    provider_source_id: &str,
    adapter: &mut CanonicalAnalysisObservables,
    cases: &mut [ActiveCase],
    trace: &mut Option<BufWriter<File>>,
) -> Result<(), String> {
    let available = SampleStamp {
        sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
        stream_epoch: tick.stream_epoch,
        sample_index: tick.sample_index + allowance,
    };
    let frame = adapter.observe(tick, available)?;
    let canonical_compressed_rms = tick
        .newest_base_feature(BaseFeature::RmsEnergy)
        .ok_or("canonical tick lacked current RMS")?;
    let evidence =
        cycle_observation_from_tick(tick).ok_or("canonical tick lacked valid cycle evidence")?;
    let rise_channels: Vec<_> = evidence
        .channels
        .iter()
        .map(|channel| channel.value)
        .collect();
    let rise_energy = rise_channels.iter().map(|v| v * v).sum();
    let support_diagnostics = if trace.is_some() {
        serde_json::to_value(adapter.support_diagnostics()).map_err(|e| e.to_string())?
    } else {
        Value::Null
    };
    let candidates: Vec<_> = frame
        .observations
        .iter()
        .filter_map(|observation| {
            if observation.source_id != provider_source_id {
                return None;
            }
            match (&observation.mode_identity, &observation.state) {
                (
                    Some(identity),
                    ObservationState::Valid {
                        value: MusicalValue::Oscillation { value },
                    },
                ) => Some(Candidate {
                    identity: *identity,
                    value: value.clone(),
                }),
                _ => None,
            }
        })
        .collect();
    let missing_mode_count = frame
        .observations
        .iter()
        .filter(|observation| {
            observation.source_id == provider_source_id
                && observation.mode_identity.is_some()
                && matches!(observation.state, ObservationState::Missing)
        })
        .count();
    let truth = input
        .fixture
        .map(|fixture| fixture.truth(stamp_seconds(frame.observation)));
    for case in cases {
        case.source.observe(&frame)?;
        let inspection = case.source.inspection(stamp_seconds(available))?;
        let selection = inspection
            .selection
            .ok_or("observed source lacked selection status")?;
        if let Some(writer) = trace.as_mut() {
            let record = TraceTick {
                kind: "tick",
                case_id: &case.spec.case_id,
                source_id: &input.manifest.source_id,
                observation: frame.observation,
                available,
                observation_time_seconds: stamp_seconds(frame.observation),
                available_time_seconds: stamp_seconds(available),
                selection: &selection,
                truth: &truth,
                target: inspection.target,
                executed_value: inspection.value,
                rise_channels: &rise_channels,
                rise_energy,
                canonical_compressed_rms,
                cycle_envelopes: &tick.cycle_envelopes,
                previous_cycle_envelopes: &tick.previous_cycle_envelopes,
                support_diagnostics: &support_diagnostics,
                candidates: &candidates,
                missing_mode_count,
            };
            serde_json::to_writer(&mut *writer, &record).map_err(|e| e.to_string())?;
            writer.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        case.ticks.push(ScoringTick {
            observation: frame.observation,
            available,
            selection,
            truth: truth.clone(),
        });
    }
    Ok(())
}

fn run_source(
    input: &InputSource,
    options: &Options,
    trace: &mut Option<BufWriter<File>>,
) -> Result<Vec<CaseReport>, String> {
    let rate = input.manifest.source_rate_hz;
    let allowance = (2 * CANONICAL_SAMPLE_RATE as u64).div_ceil(rate as u64);
    let mut timebase = AnalysisTimebase::new();
    let mut adapter = analysis_adapter(options)?;
    let mut cases: Vec<_> = input
        .manifest
        .cases
        .iter()
        .map(|spec| {
            Ok(ActiveCase {
                spec: spec.clone(),
                source: CausalRhythmSource::new(spec.config.clone())?,
                ticks: Vec::new(),
            })
        })
        .collect::<Result<_, String>>()?;
    let mut position = 0;
    for chunk in input.pcm.chunks(INGEST_BLOCK_FRAMES) {
        for tick in timebase
            .ingest(chunk, rate as usize, position)
            .map_err(|e| e.to_string())?
        {
            accept_tick(
                &tick,
                input,
                allowance,
                options.provider.source_id(),
                &mut adapter,
                &mut cases,
                trace,
            )?;
        }
        position += chunk.len() as u64;
    }
    for tick in timebase.flush() {
        accept_tick(
            &tick,
            input,
            allowance,
            options.provider.source_id(),
            &mut adapter,
            &mut cases,
            trace,
        )?;
    }
    let diagnostics = timebase.diagnostics();
    let ceiling =
        ((input.pcm.len() as u128 * CANONICAL_SAMPLE_RATE as u128).div_ceil(rate as u128)) as u64;
    let eof_available = SampleStamp {
        sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
        stream_epoch: diagnostics.stream_epoch,
        sample_index: diagnostics.canonical_sample_index.max(ceiling) + allowance,
    };
    cases
        .into_iter()
        .map(|mut case| {
            case.source.finish(eof_available)?;
            let metrics = evaluate_metrics(
                &case.ticks,
                &case.spec.config,
                &input.manifest.windows,
                &case.spec.recovery_markers,
            )?;
            Ok(CaseReport {
                case_id: case.spec.case_id,
                source_id: input.manifest.source_id.clone(),
                recipe_identity: if options.analysis_q.is_some() {
                    None
                } else {
                    Some(recipe_identity(&case.spec.config)?)
                },
                reconstruction_delay_seconds: 4.0
                    * case.spec.config.smoothing_time_constant_seconds
                    + allowance as f64 / CANONICAL_SAMPLE_RATE as f64,
                config: case.spec.config,
                reference_resampling_allowance_samples: allowance,
                canonical_tick_count: case.ticks.len(),
                eof_available,
                eof_inspection: case.source.inspection(stamp_seconds(eof_available))?,
                metrics,
            })
        })
        .collect()
}

#[derive(Default)]
struct Options {
    provider: Provider,
    suite: Suite,
    analysis_q: Option<f64>,
    output: Option<PathBuf>,
    trace: Option<PathBuf>,
    pcm: Option<PathBuf>,
    rate: Option<u32>,
    min_hz: Option<f64>,
    max_hz: Option<f64>,
}

fn options() -> Result<Option<Options>, String> {
    parse_options(std::env::args().skip(1))
}

fn parse_options(args: impl IntoIterator<Item = String>) -> Result<Option<Options>, String> {
    let mut args = args.into_iter();
    let mut result = Options::default();
    while let Some(argument) = args.next() {
        if argument == "--help" || argument == "-h" {
            println!("native_rhythm_evaluation [--provider legacy|recent] [--suite baseline|support]\n  [--analysis-q Q] [--output summary.json] [--trace trace.jsonl]\n  Default: legacy provider, unchanged baseline with seven fixed 36s PCM fixtures and nine cases.\n  Support: fixed weak/shallow/shared-carrier/slow-gap/isolated-event controls.\n  --analysis-q is a legacy-only diagnostic override with no native recipe identity.\n  External: --pcm-f32le audio.f32 --rate 48000 [--min-hz 1.5 --max-hz 2.5]\n  External input must be nonempty finite mono little-endian f32; truth is null; cannot combine with --suite support.\n  Availability is a declared reference trace, not live host delivery.");
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {argument}"))?;
        match argument.as_str() {
            "--provider" => {
                result.provider = match value.as_str() {
                    "legacy" => Provider::Legacy,
                    "recent" => Provider::Recent,
                    _ => return Err("--provider must be legacy or recent".into()),
                }
            }
            "--suite" => {
                result.suite = match value.as_str() {
                    "baseline" => Suite::Baseline,
                    "support" => Suite::Support,
                    _ => return Err("--suite must be baseline or support".into()),
                }
            }
            "--analysis-q" => {
                result.analysis_q = Some(value.parse().map_err(|_| "invalid --analysis-q")?)
            }
            "--output" => result.output = Some(value.into()),
            "--trace" => result.trace = Some(value.into()),
            "--pcm-f32le" => result.pcm = Some(value.into()),
            "--rate" => result.rate = Some(value.parse().map_err(|_| "invalid --rate")?),
            "--min-hz" => result.min_hz = Some(value.parse().map_err(|_| "invalid --min-hz")?),
            "--max-hz" => result.max_hz = Some(value.parse().map_err(|_| "invalid --max-hz")?),
            _ => return Err(format!("unknown option {argument}")),
        }
    }
    validate_options(&result)?;
    Ok(Some(result))
}

fn validate_options(options: &Options) -> Result<(), String> {
    if let Some(q) = options.analysis_q {
        if options.provider != Provider::Legacy {
            return Err("--analysis-q is a legacy-only diagnostic override".into());
        }
        if !q.is_finite() || q <= 0.0 {
            return Err("--analysis-q must be finite and > 0".into());
        }
    }
    if options.pcm.is_some() && options.suite != Suite::Baseline {
        return Err("--suite support cannot be combined with external PCM".into());
    }
    if options.pcm.is_none()
        && (options.rate.is_some() || options.min_hz.is_some() || options.max_hz.is_some())
    {
        return Err(
            "fixture rate and selectors are fixed; --rate/--min-hz/--max-hz require --pcm-f32le"
                .into(),
        );
    }
    Ok(())
}

struct ResolvedFile {
    path: PathBuf,
    #[cfg(unix)]
    metadata: Option<fs::Metadata>,
}

fn resolve_file(path: &Path, allow_missing: bool) -> Result<ResolvedFile, String> {
    match fs::canonicalize(path) {
        Ok(path) => {
            let metadata = fs::metadata(&path).map_err(|e| e.to_string())?;
            if !metadata.is_file() {
                return Err(format!("expected a regular file: {}", path.display()));
            }
            Ok(ResolvedFile {
                path,
                #[cfg(unix)]
                metadata: Some(metadata),
            })
        }
        Err(error) if allow_missing && error.kind() == std::io::ErrorKind::NotFound => {
            // A dangling final symlink is an existing unresolved path, not a
            // new output leaf. Refuse it instead of comparing the link name.
            match fs::symlink_metadata(path) {
                Ok(_) => return Err(format!("cannot resolve output: {}", path.display())),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.to_string()),
            }
            let name = path
                .file_name()
                .ok_or_else(|| format!("output lacks a file name: {}", path.display()))?;
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let parent = fs::canonicalize(parent).map_err(|e| e.to_string())?;
            if !parent.is_dir() {
                return Err(format!(
                    "output parent is not a directory: {}",
                    parent.display()
                ));
            }
            Ok(ResolvedFile {
                path: parent.join(name),
                #[cfg(unix)]
                metadata: None,
            })
        }
        Err(error) => Err(format!("cannot resolve {}: {error}", path.display())),
    }
}

fn same_file(first: &ResolvedFile, second: &ResolvedFile) -> bool {
    if first.path == second.path {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Some(first), Some(second)) = (&first.metadata, &second.metadata) {
            return first.dev() == second.dev() && first.ino() == second.ino();
        }
    }
    false
}

/// Validate every file identity before opening either output for writing.
fn validate_file_paths(options: &Options) -> Result<(), String> {
    let input = options
        .pcm
        .as_deref()
        .map(|path| resolve_file(path, false))
        .transpose()?;
    let summary = options
        .output
        .as_deref()
        .map(|path| resolve_file(path, true))
        .transpose()?;
    let trace = options
        .trace
        .as_deref()
        .map(|path| resolve_file(path, true))
        .transpose()?;
    if let (Some(summary), Some(trace)) = (&summary, &trace) {
        if same_file(summary, trace) {
            return Err("summary and trace resolve to the same file".into());
        }
    }
    if let Some(input) = &input {
        for (label, output) in [("summary", summary.as_ref()), ("trace", trace.as_ref())] {
            if output.is_some_and(|output| same_file(input, output)) {
                return Err(format!("input PCM and {label} resolve to the same file"));
            }
        }
    }
    Ok(())
}

fn external_source(options: &Options) -> Result<InputSource, String> {
    let path = options.pcm.as_ref().ok_or("missing PCM path")?;
    let rate = options
        .rate
        .ok_or("external PCM requires explicit --rate")?;
    if !(8000..=384000).contains(&rate) {
        return Err("source rate must be 8000..384000 Hz".into());
    }
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err("PCM must contain complete nonempty f32-le samples".into());
    }
    let pcm: Vec<_> = bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    if pcm.iter().any(|v| !v.is_finite()) {
        return Err("PCM samples must all be finite".into());
    }
    let duration = pcm.len() as f64 / rate as f64;
    let config = config(
        options.min_hz.unwrap_or(1.5),
        options.max_hz.unwrap_or(2.5),
        options.provider,
    );
    config.validate()?;
    let mut windows = vec![window("whole", 0.0, duration)];
    if duration > 12.0 {
        windows.push(window("held_out", 12.0, duration));
    }
    Ok(InputSource {
        manifest: SourceManifest {
            source_id: "external_pcm".into(),
            source_rate_hz: rate,
            sample_count: pcm.len(),
            duration_seconds: duration,
            pcm_sha256: pcm_sha256(&pcm),
            generator: json!({"version":null,"rng_seed":null,"input":"external mono f32-le PCM","file_name":path.file_name().map(|v| v.to_string_lossy()),"truth":null}),
            windows,
            cases: vec![CaseSpec {
                case_id: "external_pcm".into(),
                config,
                recovery_markers: Vec::new(),
            }],
        },
        pcm,
        fixture: None,
    })
}

fn run_with_options(options: Options) -> Result<(), String> {
    validate_options(&options)?;
    validate_file_paths(&options)?;
    // Freeze protocol and all fixtures/configs before any estimator execution.
    let protocol = protocol(&options)?;
    let sources = if options.pcm.is_some() {
        vec![external_source(&options)?]
    } else {
        options
            .suite
            .fixtures()
            .iter()
            .copied()
            .map(|fixture| fixture_source(fixture, options.provider))
            .collect()
    };
    let mut trace = options
        .trace
        .as_ref()
        .map(|path| File::create(path).map(BufWriter::new))
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut cases = Vec::new();
    for input in &sources {
        eprintln!(
            "Evaluating {}: {} frames at {} Hz",
            input.manifest.source_id,
            input.pcm.len(),
            input.manifest.source_rate_hz
        );
        cases.extend(run_source(input, &options, &mut trace)?);
    }
    if let Some(writer) = trace.as_mut() {
        writer.flush().map_err(|e| e.to_string())?;
    }
    let report = Report {
        protocol,
        sources: sources.into_iter().map(|source| source.manifest).collect(),
        cases,
    };
    let mut writer: Box<dyn Write> = if let Some(path) = options.output {
        Box::new(BufWriter::new(
            File::create(path).map_err(|e| e.to_string())?,
        ))
    } else {
        Box::new(std::io::stdout().lock())
    };
    serde_json::to_writer_pretty(&mut writer, &report).map_err(|e| e.to_string())?;
    writer.write_all(b"\n").map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}

fn run() -> Result<(), String> {
    let Some(options) = options()? else {
        return Ok(());
    };
    run_with_options(options)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("native rhythmic evaluation failed: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(arguments: &[&str]) -> Result<Option<Options>, String> {
        parse_options(arguments.iter().map(|argument| (*argument).to_owned()))
    }

    #[test]
    fn provider_and_suite_choices_are_explicit_and_reject_incompatible_overrides() {
        let defaults = parse(&[]).unwrap().unwrap();
        assert_eq!(defaults.provider, Provider::Legacy);
        assert_eq!(defaults.suite, Suite::Baseline);
        assert_eq!(defaults.analysis_q, None);
        let recent = parse(&["--provider", "recent", "--suite", "support"])
            .unwrap()
            .unwrap();
        assert_eq!(recent.provider, Provider::Recent);
        assert_eq!(recent.suite, Suite::Support);
        for arguments in [
            vec!["--provider", "unrecognized"],
            vec!["--suite", "unrecognized"],
            vec!["--provider", "recent", "--analysis-q", "1"],
            vec!["--analysis-q", "0"],
            vec!["--analysis-q", "NaN"],
            vec!["--analysis-q", "inf"],
            vec![
                "--suite",
                "support",
                "--pcm-f32le",
                "input.f32",
                "--rate",
                "48000",
            ],
        ] {
            assert!(parse(&arguments).is_err(), "accepted {arguments:?}");
        }
    }

    #[test]
    fn protocol_records_effective_bank_and_native_recipe_applicability() {
        for provider in [Provider::Legacy, Provider::Recent] {
            let options = Options {
                provider,
                ..Options::default()
            };
            let report = protocol(&options).unwrap();
            let adapter = analysis_adapter(&options).unwrap();
            assert_eq!(report["provider"]["source_id"], provider.source_id());
            assert_eq!(report["provider"]["native_recipe_applicable"], true);
            assert_eq!(
                report["effective_cycle_bank_config"],
                serde_json::to_value(adapter.config()).unwrap()
            );
            assert_eq!(
                config(1.5, 2.5, provider).selector.source_id,
                provider.source_id()
            );
            if provider == Provider::Recent {
                assert_eq!(report["provider"]["recipe"], recent_temporal_recipe());
            }
        }
        let diagnostic = Options {
            analysis_q: Some(2.0),
            ..Options::default()
        };
        let report = protocol(&diagnostic).unwrap();
        assert_eq!(report["effective_cycle_bank_config"]["q_cycles"], 2.0);
        assert_eq!(report["provider"]["native_recipe_applicable"], false);
        assert!(report["provider"]["recipe"].is_null());
    }

    #[test]
    fn diagnostic_case_cannot_claim_a_native_preparation_recipe() {
        let directory = tempfile::tempdir().unwrap();
        let (input, _) = input_fixture(directory.path());
        for (provider, analysis_q) in [
            (Provider::Legacy, None),
            (Provider::Legacy, Some(1.0)),
            (Provider::Recent, None),
        ] {
            let output = directory.path().join("summary.json");
            run_with_options(Options {
                provider,
                analysis_q,
                pcm: Some(input.clone()),
                rate: Some(48_000),
                output: Some(output.clone()),
                ..Options::default()
            })
            .unwrap();
            let report: Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
            let case = &report["cases"][0];
            assert_eq!(
                case["config"]["selector"]["source_id"],
                provider.source_id()
            );
            if analysis_q.is_some() {
                assert!(case["recipe_identity"].is_null());
            } else {
                assert_eq!(
                    case["recipe_identity"],
                    recipe_identity(&config(1.5, 2.5, provider)).unwrap()
                );
            }
            assert!(report["sources"][0]["generator"]["truth"].is_null());
        }
    }

    #[test]
    fn support_pcm_has_declared_absolute_and_relative_modulation_amplitudes() {
        // A 20 Hz sampling grid lands on integer cycles of the 1500 Hz
        // carrier. Its discrete Fourier coefficients exactly resolve 2/3 Hz.
        for (fixture, mean, depth_2, depth_3) in [
            (Fixture::WeakStationary, 0.0002, 0.0001, 0.0),
            (Fixture::ShallowStationary, 0.2, 0.01, 0.0),
            (Fixture::SharedCarrierDual, 0.4, 0.1, 0.01),
        ] {
            let mut actual_mean = 0.0;
            let mut actual_2 = 0.0;
            let mut actual_3 = 0.0;
            for n in 0..20 {
                let t = n as f64 / 20.0;
                let sample = fixture.sample(t) as f64;
                actual_mean += sample / 20.0;
                actual_2 += sample * (TAU * 2.0 * t).cos() / 10.0;
                actual_3 += sample * (TAU * 3.0 * t).cos() / 10.0;
            }
            assert!((actual_mean - mean).abs() < 1e-8);
            assert!((actual_2 - depth_2).abs() < 1e-8);
            assert!((actual_3 - depth_3).abs() < 1e-8);
            assert!(fixture.sample(1.0 / 6000.0).abs() < 1e-12);
        }
        let truth = Fixture::SharedCarrierDual.truth(0.25);
        assert_eq!(truth.len(), 2);
        assert_eq!(truth[0].frequency_hz, 2.0);
        assert_eq!(truth[1].frequency_hz, 3.0);
        assert_eq!(truth[1].phase_radians, TAU * 0.75);
    }

    #[test]
    fn slow_control_fills_multiple_periods_and_has_fixed_absent_tail() {
        let source = fixture_source(Fixture::SlowTailGap, Provider::Legacy);
        assert_eq!(source.manifest.duration_seconds, 64.0);
        assert_eq!(source.manifest.sample_count, 64 * 48_000);
        let case = &source.manifest.cases[0];
        assert_eq!(
            (case.config.selector.min_hz, case.config.selector.max_hz),
            (0.2, 0.3)
        );
        let active = source
            .manifest
            .windows
            .iter()
            .find(|window| window.label == "four_periods_elapsed")
            .unwrap();
        assert_eq!((active.start_seconds, active.end_seconds), (16.0, 40.0));
        assert_eq!(Fixture::SlowTailGap.truth(39.999)[0].frequency_hz, 0.25);
        assert!(Fixture::SlowTailGap.truth(40.0).is_empty());
        assert!(source.pcm[40 * 48_000..]
            .iter()
            .all(|sample| *sample == 0.0));
    }

    #[test]
    fn isolated_events_have_known_absent_periodic_truth_without_erasing_the_pcm_event() {
        for fixture in [Fixture::IsolatedPulse, Fixture::IsolatedOnset] {
            for t in [0.0, 11.9, 12.0, 12.25, 12.5, 20.0, 35.0] {
                assert!(fixture.truth(t).is_empty());
            }
        }
        assert!((Fixture::IsolatedPulse.sample(12.25) as f64 - 0.3).abs() < 2e-8);
        assert!((Fixture::IsolatedPulse.sample(12.5) as f64 - 0.2).abs() < 1e-8);
        assert_eq!(Fixture::IsolatedOnset.sample(11.0), 0.0);
        assert!((Fixture::IsolatedOnset.sample(12.0) as f64 - 0.2).abs() < 1e-8);
    }

    #[test]
    fn generator_truth_is_phase_continuous_and_matches_instantaneous_frequency() {
        for fixture in [Fixture::Stationary, Fixture::Step, Fixture::Chirp] {
            for t in [1.0, 12.0, 12.4, 17.8, 24.0, 29.7, 30.0, 35.0] {
                let h = 1e-5;
                let derivative =
                    (fixture.clock(t + h).0 - fixture.clock(t - h).0) / (2.0 * h * TAU);
                assert!((derivative - fixture.clock(t).1).abs() < 1e-7);
            }
        }
        let h = 1e-8;
        for (fixture, t) in [
            (Fixture::Step, 18.0),
            (Fixture::Chirp, 12.0),
            (Fixture::Chirp, 30.0),
        ] {
            assert!((fixture.clock(t + h).0 - fixture.clock(t - h).0).abs() < 4e-7);
        }
    }

    #[test]
    fn controls_and_cut_have_no_active_modulation_truth() {
        for fixture in [Fixture::Tone, Fixture::Silence] {
            assert!(fixture.truth(15.0).is_empty());
        }
        assert_eq!(Fixture::Interruption.sample(18.5), 0.0);
        assert!(Fixture::Interruption.truth(16.0).is_empty());
        assert!(Fixture::Interruption.truth(19.999).is_empty());
        assert_eq!(
            Fixture::Interruption.truth(20.0)[0].phase_radians,
            TAU * 2.0 * 20.0
        );
        assert_eq!(Fixture::Dual.truth(7.0).len(), 2);
        assert_eq!(Fixture::Chirp.clock(12.0).1, 2.0);
        assert_eq!(Fixture::Chirp.clock(30.0).1, 3.0);
    }

    fn input_fixture(directory: &Path) -> (PathBuf, Vec<u8>) {
        let path = directory.join("input.f32");
        let bytes: Vec<_> = [0.25_f32, -0.5, 0.125, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        fs::write(&path, &bytes).unwrap();
        (path, bytes)
    }

    #[test]
    fn parent_path_alias_cannot_overwrite_input_or_create_the_other_output() {
        let directory = tempfile::tempdir().unwrap();
        let (input, bytes) = input_fixture(directory.path());
        let nested = directory.path().join("nested");
        fs::create_dir(&nested).unwrap();
        let trace = directory.path().join("untouched.jsonl");
        let error = run_with_options(Options {
            pcm: Some(input.clone()),
            rate: Some(48_000),
            output: Some(nested.join("../input.f32")),
            trace: Some(trace.clone()),
            ..Options::default()
        })
        .unwrap_err();
        assert!(error.contains("same file"), "{error}");
        assert_eq!(fs::read(input).unwrap(), bytes);
        assert!(!trace.exists());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_and_hardlink_outputs_cannot_overwrite_input() {
        let directory = tempfile::tempdir().unwrap();
        let (input, bytes) = input_fixture(directory.path());
        for hardlink in [false, true] {
            let alias = directory
                .path()
                .join(if hardlink { "hardlink" } else { "symlink" });
            if hardlink {
                fs::hard_link(&input, &alias).unwrap();
            } else {
                std::os::unix::fs::symlink(&input, &alias).unwrap();
            }
            let summary = directory.path().join("untouched.json");
            let error = run_with_options(Options {
                pcm: Some(input.clone()),
                rate: Some(48_000),
                output: Some(summary.clone()),
                trace: Some(alias),
                ..Options::default()
            })
            .unwrap_err();
            assert!(error.contains("same file"), "{error}");
            assert_eq!(fs::read(&input).unwrap(), bytes);
            assert!(!summary.exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn new_outputs_under_symlinked_parent_cannot_resolve_to_one_file() {
        let directory = tempfile::tempdir().unwrap();
        let (input, bytes) = input_fixture(directory.path());
        let real = directory.path().join("real");
        let alias = directory.path().join("alias");
        fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, &alias).unwrap();
        let output = real.join("new.json");
        let trace = alias.join("new.json");
        let error = run_with_options(Options {
            pcm: Some(input.clone()),
            rate: Some(48_000),
            output: Some(output.clone()),
            trace: Some(trace.clone()),
            ..Options::default()
        })
        .unwrap_err();
        assert!(error.contains("same file"), "{error}");
        assert_eq!(fs::read(input).unwrap(), bytes);
        assert!(!output.exists());
        assert!(!trace.exists());
    }
}
