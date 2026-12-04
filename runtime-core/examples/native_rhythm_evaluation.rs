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
use runtime_core::features::FEATURE_VERSION;
use runtime_core::musical_observables::{
    CanonicalAnalysisObservables, ModeIdentity, MusicalValue, ObservationState, Oscillation,
    SampleStamp, SelectionOutcome, CYCLES_SOURCE, MUSICAL_OBSERVABLES_VERSION,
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
const REPORT_VERSION: &str = "native-rhythm-evaluation/1";
const DURATION_SECONDS: f64 = 36.0;
const INGEST_BLOCK_FRAMES: usize = 8192;

#[derive(Clone, Copy)]
enum Fixture {
    Stationary,
    Dual,
    Interruption,
    Step,
    Chirp,
    Tone,
    Silence,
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
        }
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
            _ => (TAU * 2.0 * t, 2.0),
        }
    }

    fn sample(self, t: f64) -> f32 {
        let am = |carrier: f64, phase: f64| (0.2 + 0.1 * phase.cos()) * (TAU * carrier * t).cos();
        match self {
            Self::Silence => 0.0,
            Self::Tone => (0.2 * (TAU * 1500.0 * t).cos()) as f32,
            Self::Interruption if (16.0..20.0).contains(&t) => 0.0,
            Self::Dual => (am(220.0, TAU * 2.0 * t) + am(1500.0, TAU * 3.0 * t)) as f32,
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
            Self::Silence | Self::Tone => Vec::new(),
            Self::Interruption if (16.0..20.0).contains(&t) => Vec::new(),
            Self::Dual => vec![
                component("am_2hz_at_220hz", 2.0, TAU * 2.0 * t),
                component("am_3hz_at_1500hz", 3.0, TAU * 3.0 * t),
            ],
            _ => {
                let (phase, frequency) = self.clock(t);
                vec![component("am_at_1500hz", frequency, phase)]
            }
        }
    }

    fn specification(self) -> Value {
        json!({
            "version": GENERATOR_VERSION,
            "fixture": self.id(),
            "rng_seed": null,
            "determinism": "closed-form f64 synthesis cast once to mono f32; no RNG",
            "pcm": "mono f32; no post-normalization; time n/source_rate_hz",
            "carrier_hz": if matches!(self, Self::Dual) { vec![220.0, 1500.0] } else { vec![1500.0] },
            "amplitude_formula": "(0.2 + 0.1*cos(modulation_phase))*cos(2*pi*carrier_hz*t); sum for dual; unmodulated tone amplitude 0.2; silence amplitude 0",
            "clock_formula": match self {
                Self::Step => "phase=2*pi*(2*t+0.7*max(t-18,0)); frequency 2 before 18s, 2.7 thereafter",
                Self::Chirp => "2Hz until 12s; u=(t-12)/18, f=2+3*u^2-2*u^3, phase cycles=2*t+18*(u^3-u^4/2) on [12,30); 3Hz thereafter with continuous phase",
                Self::Dual => "independent component phases 2*pi*2*t and 2*pi*3*t, on separate carriers",
                Self::Interruption => "phase=2*pi*2*t; exact zero PCM on [16,20); phase continues internally and resumes without estimator reset; no active truth during zero PCM",
                Self::Tone | Self::Silence => "no active amplitude-modulation truth",
                Self::Stationary => "phase=2*pi*2*t",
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
    recipe_identity: String,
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
    candidates: &'a [Candidate],
    coasting_mode_count: usize,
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

fn config(min_hz: f64, max_hz: f64) -> RhythmSourceConfig {
    let mut config = RhythmSourceConfig::default();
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

fn fixture_source(fixture: Fixture) -> InputSource {
    let rate = CANONICAL_SAMPLE_RATE as u32;
    let count = (DURATION_SECONDS * rate as f64) as usize;
    let pcm: Vec<_> = (0..count)
        .map(|n| fixture.sample(n as f64 / rate as f64))
        .collect();
    let mut windows = vec![
        window("whole", 0.0, DURATION_SECONDS),
        window("calibration_prefix", 6.0, 12.0),
        window("held_out", 12.0, DURATION_SECONDS),
    ];
    let mut markers = Vec::new();
    if !matches!(fixture, Fixture::Dual | Fixture::Tone | Fixture::Silence) {
        markers.push(marker(
            "initial_acquisition",
            0.0,
            12.0,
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
        _ => {}
    }
    let variants = match fixture {
        Fixture::Dual => vec![("low", 1.5, 2.5), ("high", 2.5, 3.5), ("broad", 1.5, 3.5)],
        Fixture::Step | Fixture::Chirp => vec![("broad", 1.5, 3.5)],
        _ => vec![("narrow", 1.5, 2.5)],
    };
    let cases = variants
        .into_iter()
        .map(|(suffix, min, max)| CaseSpec {
            case_id: format!("{}_{suffix}", fixture.id()),
            config: config(min, max),
            recovery_markers: markers.clone(),
        })
        .collect();
    InputSource {
        manifest: SourceManifest {
            source_id: fixture.id().into(),
            source_rate_hz: rate,
            sample_count: pcm.len(),
            duration_seconds: DURATION_SECONDS,
            pcm_sha256: pcm_sha256(&pcm),
            generator: fixture.specification(),
            windows,
            cases,
        },
        pcm,
        fixture: Some(fixture),
    }
}

fn protocol() -> Value {
    let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    json!({
        "version": REPORT_VERSION,
        "purpose": "controlled characterization of the existing native rhythmic source; no estimator tuning or beat/onset claim",
        "versions": {"analysis":ANALYSIS_PIPELINE_VERSION,"features":FEATURE_VERSION,"cycle_bank":CYCLE_BANK_VERSION,"observables":MUSICAL_OBSERVABLES_VERSION,"project_rhythm":PROJECT_RHYTHM_VERSION},
        "source_sha256": {
            "runner": hash(include_bytes!("native_rhythm_evaluation.rs")),
            "scoring": hash(include_bytes!("support/native_rhythm_metrics.rs")),
            "project_musical": hash(include_bytes!("../src/project_musical.rs")),
            "musical_observables": hash(include_bytes!("../src/musical_observables.rs")),
            "timebase": hash(include_bytes!("../src/timebase.rs")),
            "cycle_bank": hash(include_bytes!("../src/cycle_bank.rs")),
            "features": hash(include_bytes!("../src/features.rs")),
            "controller": hash(include_bytes!("../src/controller.rs")),
            "cargo_lock": hash(include_bytes!("../../Cargo.lock")),
        },
        "fixed_cycle_bank_config": CycleBankConfig::default(),
        "analysis": {
            "canonical_sample_rate_hz":CANONICAL_SAMPLE_RATE,"hop_samples":CANONICAL_HOP_LENGTH,
            "fft_samples":N_FFT,"feature_window_frames":WINDOW_FRAMES,
            "ingest_block_source_frames":INGEST_BLOCK_FRAMES,"channel_names":CYCLE_OBSERVATION_CHANNELS,
            "availability":"reference replay: hop boundary plus ceil(2*48000/source_rate_hz) canonical samples; not measured host block-delivery latency",
            "eof":"flush only complete canonical hops; release at max(canonical frame count,ceil(source frame count*48000/source rate))+reference allowance",
            "rise_energy":"sum of squared current canonical directional-rise channel values; no reimplementation of the Rust timing transform",
            "candidate_scope":"all valid current temporal modes; not range/confidence filtered; coasting modes counted separately",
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
            "coverage":"all observation opportunities in half-open fixed windows; report missing/ambiguous/invalid and selected counts separately from selected-only errors",
            "delivery_occupancy":"integrate last delivered selection over [available_i,available_(i+1)), clipped to each window; hold a pre-window state into the window; last observation wins at equal delivery times",
            "frequency_correct_relative_tolerance":metrics::CORRECT_FREQUENCY_RELATIVE_TOLERANCE,
            "sustained_observation_seconds":metrics::SUSTAINED_SECONDS,
            "recovery":"consecutive selected canonical hops, >=0.5s observation span, each within 5% of unique truth; identity changes do not reset this frequency-only criterion; observation must be at/after event; report actual confirmation availability separately from run-start; missing loss requires consecutive Missing states, ambiguity does not count",
            "zero_pcm_gap":"truth is empty while PCM is zero; selected occupancy measures residual persistence, not calibrated false-positive probability; do not extend the gap until loss succeeds",
            "controls":"unmodulated tone and silence carry empty active modulation truth; external PCM carries null truth",
            "reconstruction_delay":"4*tau plus reference allowance is a low-frequency reconstruction diagnostic, not a phase correction, onset guarantee, or bounded-support release time",
        },
        "limitations":["synthetic amplitude-modulation fixtures are not real-performance validation","confidence is an uncalibrated deterministic score","no learned model, score follower, perceptual beat reference, or forecasting evaluation","CausalRhythmSource retains O(observations) worker/reference history; no real-time allocation claim"],
    })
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
    let evidence =
        cycle_observation_from_tick(tick).ok_or("canonical tick lacked valid cycle evidence")?;
    let rise_channels: Vec<_> = evidence
        .channels
        .iter()
        .map(|channel| channel.value)
        .collect();
    let rise_energy = rise_channels.iter().map(|v| v * v).sum();
    let candidates: Vec<_> = frame
        .observations
        .iter()
        .filter_map(|observation| {
            if observation.source_id != CYCLES_SOURCE {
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
    let coasting_mode_count = frame
        .observations
        .iter()
        .filter(|observation| {
            observation.source_id == CYCLES_SOURCE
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
                candidates: &candidates,
                coasting_mode_count,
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
    trace: &mut Option<BufWriter<File>>,
) -> Result<Vec<CaseReport>, String> {
    let rate = input.manifest.source_rate_hz;
    let allowance = (2 * CANONICAL_SAMPLE_RATE as u64).div_ceil(rate as u64);
    let mut timebase = AnalysisTimebase::new();
    let mut adapter = CanonicalAnalysisObservables::new(CycleBankConfig::default())?;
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
            accept_tick(&tick, input, allowance, &mut adapter, &mut cases, trace)?;
        }
        position += chunk.len() as u64;
    }
    for tick in timebase.flush() {
        accept_tick(&tick, input, allowance, &mut adapter, &mut cases, trace)?;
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
                recipe_identity: recipe_identity(&case.spec.config)?,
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
    output: Option<PathBuf>,
    trace: Option<PathBuf>,
    pcm: Option<PathBuf>,
    rate: Option<u32>,
    min_hz: Option<f64>,
    max_hz: Option<f64>,
}

fn options() -> Result<Option<Options>, String> {
    let mut args = std::env::args().skip(1);
    let mut result = Options::default();
    while let Some(argument) = args.next() {
        if argument == "--help" || argument == "-h" {
            println!("native_rhythm_evaluation [--output summary.json] [--trace trace.jsonl]\n  Default: seven fixed 36s PCM fixtures, nine authored selector cases.\n  External: --pcm-f32le audio.f32 --rate 48000 [--min-hz 1.5 --max-hz 2.5]\n  External input must be nonempty finite mono little-endian f32; truth is null.\n  Availability is a declared reference trace, not live host delivery.");
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {argument}"))?;
        match argument.as_str() {
            "--output" => result.output = Some(value.into()),
            "--trace" => result.trace = Some(value.into()),
            "--pcm-f32le" => result.pcm = Some(value.into()),
            "--rate" => result.rate = Some(value.parse().map_err(|_| "invalid --rate")?),
            "--min-hz" => result.min_hz = Some(value.parse().map_err(|_| "invalid --min-hz")?),
            "--max-hz" => result.max_hz = Some(value.parse().map_err(|_| "invalid --max-hz")?),
            _ => return Err(format!("unknown option {argument}")),
        }
    }
    if result.pcm.is_none()
        && (result.rate.is_some() || result.min_hz.is_some() || result.max_hz.is_some())
    {
        return Err(
            "fixture rate and selectors are fixed; --rate/--min-hz/--max-hz require --pcm-f32le"
                .into(),
        );
    }
    Ok(Some(result))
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
    let config = config(options.min_hz.unwrap_or(1.5), options.max_hz.unwrap_or(2.5));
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
    validate_file_paths(&options)?;
    // Freeze protocol and all fixtures/configs before any estimator execution.
    let protocol = protocol();
    let sources = if options.pcm.is_some() {
        vec![external_source(&options)?]
    } else {
        [
            Fixture::Stationary,
            Fixture::Dual,
            Fixture::Interruption,
            Fixture::Step,
            Fixture::Chirp,
            Fixture::Tone,
            Fixture::Silence,
        ]
        .into_iter()
        .map(fixture_source)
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
        cases.extend(run_source(input, &mut trace)?);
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
