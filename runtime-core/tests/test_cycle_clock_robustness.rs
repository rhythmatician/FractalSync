//! Matched causal comparisons for waveform-change handling and acquisition.
//! Reproduce: cargo test -p runtime_core --release --test test_cycle_clock_robustness -- --nocapture
#[path = "support/clock_acquisition.rs"]
mod clock_acquisition;
#[path = "support/clock_followup_fixtures.rs"]
mod fixtures;
#[path = "support/joint_cycle_clock.rs"]
mod joint_cycle_clock;
#[path = "support/phase_structure.rs"]
#[allow(dead_code)]
mod phase_structure;
#[path = "support/shape_clock.rs"]
// The shared module also contains the rejected consensus ablation, which is
// exercised by test_shape_clock rather than by this comparison matrix.
#[allow(dead_code)]
mod shape_clock;

use clock_acquisition::ClockAcquisition;
use fixtures::{accent, Fixture, FIXTURES};
use joint_cycle_clock::{Policy, ProfileClock};
use phase_structure::{basis, Fit};
use runtime_core::controller::{HOP_LENGTH, SAMPLE_RATE};
use runtime_core::cycle_bank::{
    CycleBank, CycleBankConfig, CycleEvidenceChannel, CycleMode, CycleObservation,
};
use serde_json::{json, Value};
use shape_clock::{ShapeClock, ShapePolicy};
use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::io::Write;

const DT: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;
const DURATION: f64 = 52.0;
const WARMUP: f64 = 12.0;
const HORIZON_HOPS: usize = 12;
const HARMONICS: [usize; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
const METHODS: [&str; 7] = [
    "global_bank_seed",
    "shape_bank_seed",
    "global_validated_seed",
    "shape_validated_seed",
    "smoothed_bank_rate",
    "frozen_bank_seed",
    "ideal_current_clock",
];
// Fixed before the full matrix is scored. Candidate block counts are separately
// preserved by test_shape_clock; this file never chooses a policy by truth.
const SHAPE_BLOCKS: usize = 4;

#[derive(Clone, Copy)]
struct BankSeed {
    hz: f64,
    ids: (u64, u64),
    time: f64,
}

fn nominate(bank: &CycleBank, modes: &[CycleMode], time: f64) -> Option<BankSeed> {
    bank.latest_relations()
        .into_iter()
        .filter_map(|r| {
            let ids = match (r.m, r.n) {
                (4, 3) => (r.i_id, r.j_id),
                (3, 4) => (r.j_id, r.i_id),
                _ => return None,
            };
            let a = modes.iter().find(|m| m.id == ids.0)?;
            let b = modes.iter().find(|m| m.id == ids.1)?;
            let hz = (a.frequency_hz / 3.0 + b.frequency_hz / 4.0) * 0.5;
            if a.missing_observations > 0
                || b.missing_observations > 0
                || a.confidence.min(b.confidence) < 0.15
                || r.phase_stability > 0.15
                || !(0.45..=0.85).contains(&hz)
            {
                return None;
            }
            Some((
                a.strength.min(b.strength) * a.confidence.min(b.confidence),
                BankSeed { hz, ids, time },
            ))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, s)| s)
}

fn pair_rate(modes: &[CycleMode], ids: (u64, u64)) -> Option<f64> {
    let a = modes
        .iter()
        .find(|m| m.id == ids.0 && m.missing_observations == 0)?;
    let b = modes
        .iter()
        .find(|m| m.id == ids.1 && m.missing_observations == 0)?;
    let f = (a.frequency_hz / 3.0 + b.frequency_hz / 4.0) * 0.5;
    (((4.0 * a.frequency_hz - 3.0 * b.frequency_hz).abs() / (3.0 * b.frequency_hz) <= 0.02)
        && (0.45..=0.85).contains(&f))
    .then_some(f)
}

#[derive(Clone, Copy, Default)]
struct Error {
    n: usize,
    sum: f64,
    sse: f64,
    peak: f64,
}
impl Error {
    fn add(&mut self, x: f64) {
        self.n += 1;
        self.sum += x;
        self.sse += x * x;
        self.peak = self.peak.max(x.abs());
    }
    fn record(self) -> Value {
        json!({"count":self.n,"bias":(self.n>0).then(||self.sum/self.n as f64),
        "rmse":(self.n>0).then(||(self.sse/self.n as f64).sqrt()),
        "max_abs":(self.n>0).then_some(self.peak)})
    }
}

enum Engine {
    Global(ProfileClock),
    Shape(ShapeClock),
}
impl Engine {
    fn observe(&mut self, t: f64, x: Option<[f64; 2]>) {
        assert!(match self {
            Self::Global(c) => c.observe(t, x),
            Self::Shape(c) => c.observe(t, x),
        });
    }
    fn state(&self) -> (f64, f64, f64, bool) {
        match self {
            Self::Global(c) => (c.theta, c.hz, c.slope, c.supported()),
            Self::Shape(c) => (c.theta, c.hz, c.slope, c.supported()),
        }
    }
    fn phase_at(&self, seconds: f64) -> Option<f64> {
        match self {
            Self::Global(c) => c.phase_at(seconds),
            Self::Shape(c) => c.phase_at(seconds),
        }
    }
    fn wave_at(&self, seconds: f64) -> Option<[f64; 2]> {
        match self {
            Self::Global(c) => c.waveform_forecast(seconds),
            Self::Shape(c) => c.waveform_forecast(seconds),
        }
    }
    fn diagnostics(&self) -> Value {
        match self {
            Self::Global(c) => {
                json!({"accepted_fits":c.accepted_fits,"rejected_fits":c.rejected_fits,
            "boundary_fits":c.boundary_fits,"last_residual_fraction":c.last_residual_fraction})
            }
            Self::Shape(c) => {
                json!({"accepted_fits":c.accepted_fits,"rejected_fits":c.rejected_fits,
            "boundary_fits":c.boundary_fits,"weak_fundamental_fits":c.weak_fundamental_fits,
            "last_residual_fraction":c.last_residual_fraction,
            "last_fundamental_fraction":c.last_fundamental_fraction,
            "last_fixed_slope_rate_curvature":c.last_rate_curvature})
            }
        }
    }
}

struct State {
    initialized: Option<f64>,
    engine: Option<Engine>,
    theta: f64,
    hz: f64,
    slope: f64,
    valid: bool,
    fit: Fit,
    gauge: Option<f64>,
    frequency: Error,
    phase: Error,
    target: Error,
    anchor: Error,
    supported: usize,
    event_frequency: [Error; 4],
    event_target: [Error; 4],
    trace: Vec<Value>,
    first_supported: Option<f64>,
    first_forecast: Option<f64>,
    last_phase_error: Option<f64>,
}
impl State {
    fn new() -> Self {
        Self {
            initialized: None,
            engine: None,
            theta: 0.0,
            hz: 0.0,
            slope: 0.0,
            valid: false,
            fit: Fit::new(17),
            gauge: None,
            frequency: Error::default(),
            phase: Error::default(),
            target: Error::default(),
            anchor: Error::default(),
            supported: 0,
            event_frequency: [Error::default(); 4],
            event_target: [Error::default(); 4],
            trace: Vec::new(),
            first_supported: None,
            first_forecast: None,
            last_phase_error: None,
        }
    }
    fn initialize(&mut self, t: f64, hz: f64, slope: f64, engine: Option<Engine>) {
        self.initialized = Some(t);
        self.hz = hz;
        self.slope = slope;
        self.engine = engine;
    }
}

fn profile_engine(t: f64, hz: f64, slope: f64, shape: bool) -> Engine {
    if shape {
        let mut c = ShapeClock::new(
            t,
            hz,
            DT,
            ShapePolicy {
                blocks: SHAPE_BLOCKS,
            },
        );
        c.slope = slope;
        Engine::Shape(c)
    } else {
        let mut c = ProfileClock::new(
            t,
            hz,
            DT,
            Policy {
                harmonics: 4,
                chirp: true,
            },
        );
        c.slope = slope;
        Engine::Global(c)
    }
}

fn segment(t: f64, event: f64) -> usize {
    if t < event {
        0
    } else if t < event + 4.0 {
        1
    } else if t < event + 8.0 {
        2
    } else {
        3
    }
}

struct Forecast {
    due: usize,
    origin: f64,
    target: [Option<f64>; 7],
    wave: [Option<[f64; 2]>; 4],
}

fn run(fixture: Fixture) -> Value {
    let mut cfg = CycleBankConfig::default();
    cfg.f_min_hz = 0.35;
    cfg.f_max_hz = 6.0;
    cfg.q_cycles = 4.0;
    let mut bank = CycleBank::new(cfg);
    let mut acquisition = ClockAcquisition::new(0.0, DT);
    let mut bank_seed: Option<BankSeed> = None;
    let mut last_pair = None;
    let mut states: [State; 7] = std::array::from_fn(|_| State::new());
    states[6].initialize(0.0, fixture.base_hz, 0.0, None);
    let mut pending: VecDeque<Forecast> = VecDeque::new();
    let mut paired = [[[Error::default(); 2]; 7]; 7];
    let mut evaluated = 0usize;
    let mut eligible = 0usize;
    let steps = (DURATION / DT).floor() as usize;
    let horizon = HORIZON_HOPS as f64 * DT;
    let start = std::time::Instant::now();
    for n in 1..=steps {
        let t = n as f64 * DT;
        let (theta, hz) = fixture.reference(t);
        let x = fixture.anchors(n, t, theta);
        let y = accent(theta);
        // Every forecast is committed before its scored observation is seen.
        while pending.front().is_some_and(|p| p.due == n) {
            let p = pending.pop_front().unwrap();
            for i in 0..7 {
                if let Some(v) = p.target[i] {
                    states[i].target.add(v - y);
                    states[i].event_target[segment(p.origin, fixture.event)].add(v - y);
                }
                for j in i + 1..7 {
                    if let (Some(a), Some(b)) = (p.target[i], p.target[j]) {
                        paired[i][j][0].add(a - y);
                        paired[i][j][1].add(b - y);
                    }
                }
            }
            if let Some(x) = x {
                for j in 0..4 {
                    if let Some(pred) = p.wave[j] {
                        for k in 0..2 {
                            states[j].anchor.add(pred[k] - x[k]);
                        }
                    }
                }
            }
        }

        assert!(acquisition.observe(t, x));
        if states[2].initialized.is_none() {
            if let Some(seed) = acquisition.acquired() {
                for j in 2..4 {
                    states[j].initialize(
                        t,
                        seed.hz,
                        seed.slope,
                        Some(profile_engine(t, seed.hz, seed.slope, j == 3)),
                    );
                }
            }
        }
        let bx = x.unwrap_or([0.0; 2]); // Legacy interface has no missing-data mask.
        bank.observe(&CycleObservation {
            sample_index: n as u64 * HOP_LENGTH as u64,
            dt_seconds: DT,
            stream_epoch: 1,
            channels: vec![
                CycleEvidenceChannel::new("anchor_a", bx[0]),
                CycleEvidenceChannel::new("anchor_b", bx[1]),
            ],
        })
        .unwrap();
        let modes = bank.modes();
        if bank_seed.is_none() && t >= 6.0 {
            if let Some(seed) = nominate(&bank, &modes, t) {
                bank_seed = Some(seed);
                last_pair = Some(t);
                for j in [0, 1, 4, 5] {
                    states[j].initialize(
                        t,
                        seed.hz,
                        0.0,
                        (j < 2).then(|| profile_engine(t, seed.hz, 0.0, j == 1)),
                    );
                }
            }
        }
        let rate = bank_seed.and_then(|s| x.and_then(|_| pair_rate(&modes, s.ids)));
        if rate.is_some() {
            last_pair = Some(t);
        }
        let mut predictions = [None; 7];
        let mut waves = [None; 4];
        if t >= WARMUP {
            evaluated += 1;
        }
        for j in 0..7 {
            let a = &mut states[j];
            if a.initialized.is_none_or(|time| time >= t) {
                if t >= WARMUP && n % 8 == 0 {
                    a.trace
                        .push(json!([t, hz, Value::Null, Value::Null, false]));
                }
                continue;
            }
            let previous = a.theta;
            if let Some(c) = a.engine.as_mut() {
                c.observe(t, x);
                (a.theta, a.hz, a.slope, a.valid) = c.state();
            } else if j == 6 {
                a.theta = theta;
                a.hz = hz;
                a.valid = true;
            } else {
                let old = a.hz;
                if j == 4 {
                    if let Some(rate) = rate {
                        a.hz += -(-DT * bank_seed.unwrap().hz).exp_m1() * (rate - a.hz);
                    }
                }
                a.theta += TAU * 0.5 * (old + a.hz) * DT;
                a.valid = j == 5 || last_pair.is_some_and(|last| t - last <= 0.7);
            }
            let delta = a.theta - previous;
            assert!(a.fit.update(
                delta,
                &basis(a.theta, &HARMONICS),
                (a.valid && fixture.score_generating_clock()).then_some(y),
                8
            ));
            if a.valid {
                a.first_supported.get_or_insert(t);
                let future = if let Some(c) = a.engine.as_ref() {
                    c.phase_at(horizon)
                } else {
                    Some(a.theta + TAU * (a.hz * horizon + 0.5 * a.slope * horizon * horizon))
                };
                predictions[j] = future.and_then(|p| a.fit.forecast(&basis(p, &HARMONICS)));
                if predictions[j].is_some() {
                    a.first_forecast.get_or_insert(t);
                }
            }
            if j < 4 {
                waves[j] = a.engine.as_ref().and_then(|c| c.wave_at(horizon));
            }
            if t >= WARMUP {
                a.supported += usize::from(a.valid);
                if fixture.score_generating_clock() {
                    let gauge = *a.gauge.get_or_insert(a.theta - theta);
                    let error = a.theta - theta - gauge;
                    a.last_phase_error = Some(error);
                    a.frequency.add(a.hz - hz);
                    a.phase.add(error);
                    a.event_frequency[segment(t, fixture.event)].add(a.hz - hz);
                }
                if n % 8 == 0 {
                    a.trace
                        .push(json!([t, hz, a.hz, a.last_phase_error, a.valid]));
                }
            }
        }
        if t >= WARMUP && n + HORIZON_HOPS <= steps {
            eligible += 1;
            pending.push_back(Forecast {
                due: n + HORIZON_HOPS,
                origin: t,
                target: predictions,
                wave: waves,
            });
        }
    }
    let comparisons: Vec<Value> = (0..7)
        .flat_map(|i| (i + 1..7).map(move |j| (i, j)))
        .map(|(i, j)| {
            json!({"a":METHODS[i],"b":METHODS[j],"a_error":paired[i][j][0].record(),
            "b_error":paired[i][j][1].record()})
        })
        .collect();
    let methods:Vec<Value>=states.iter().enumerate().map(|(j,a)|json!({
        "method":METHODS[j],"initialized_at":a.initialized,"first_supported":a.first_supported,
        "first_forecast":a.first_forecast,"supported_ticks":a.supported,
        "frequency_error_hz":a.frequency.record(),"unwrapped_phase_error_rad":a.phase.record(),
        "last_unwrapped_phase_error_rad":a.last_phase_error,"target_forecast":a.target.record(),
        "anchor_forecast":a.anchor.record(),"event_frequency":a.event_frequency.map(|e|e.record()),
        "event_target_forecast":a.event_target.map(|e|e.record()),
        "diagnostics":a.engine.as_ref().map(|c|c.diagnostics()),
        "trace_columns":["time","generating_hz","estimated_hz","unwrapped_phase_error","supported"],
        "trace":a.trace,
    })).collect();
    let acquired=acquisition.acquired().map(|s|json!({"time":s.time,"hz":s.hz,"slope":s.slope,
        "generating_rate_error_hz":fixture.score_generating_clock().then(||s.hz-fixture.reference(s.time).1),
        "train_residual_fraction":s.train_residual_fraction,"validation_residual_fraction":s.validation_residual_fraction,
        "alternate_hz":s.alternate_hz,"alternate_cost":s.alternate_cost}));
    let attempts: Vec<Value> = acquisition
        .attempts
        .iter()
        .map(|a| {
            json!({"time":a.time,"best_hz":a.best_hz,
        "best_cost":a.best_cost,"alternate_hz":a.alternate_hz,"alternate_cost":a.alternate_cost,
        "ambiguous":a.ambiguous,"entered_validation":a.entered_validation})
        })
        .collect();
    json!({"fixture":fixture.name,"duration_seconds":DURATION,"warmup_seconds":WARMUP,
        "hop_seconds":DT,"horizon_seconds":horizon,"evaluated_ticks":evaluated,"eligible_origins":eligible,
        "shape_blocks":SHAPE_BLOCKS,"event_time":fixture.event,
        "event_windows":["before event","event to +4s","+4s to +8s","after +8s"],
        "score_generating_clock":fixture.score_generating_clock(),
        "bank_seed":bank_seed.map(|s|json!({"hz":s.hz,"time":s.time,"ids":[s.ids.0,s.ids.1],
            "generating_rate_error_hz":fixture.score_generating_clock().then(||s.hz-fixture.reference(s.time).1)})),
        "validated_seed":acquired,"acquisition_attempts":attempts,
        "validation_rejections":acquisition.validation_rejections,
        "methods":methods,"paired_target_forecasts":comparisons,"elapsed_seconds":start.elapsed().as_secs_f64()})
}

#[test]
fn measured_clock_robustness_matrix() {
    for fixture in FIXTURES {
        writeln!(
            std::io::stdout().lock(),
            "CLOCK_ROBUSTNESS_RESULT {}",
            run(fixture)
        )
        .unwrap();
    }
}
