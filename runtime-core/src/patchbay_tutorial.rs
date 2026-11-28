//! Fixed-binding scale and turn commands for the first Player lesson.
use num_complex::Complex64;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ReferenceStep {
    pub command: EffectCommand,
    pub end: [f64; 2],
    pub measured: Option<[f64; 2]>,
}

/// First-order kinematic replay, with endpoint motion measured independently
/// in multiplier coordinates. This replay does not actuate Physics.
pub fn reference_step(
    c: Complex64,
    phases: [f64; 2],
    gains: [f64; 2],
    max_speed: f64,
    dt: f64,
) -> Option<ReferenceStep> {
    advance_reference(
        c,
        location_command(c, phases, gains, max_speed)?,
        max_speed,
        dt,
    )
}

pub fn rotating_reference_step(
    c: Complex64,
    phase_vectors: [[f64; 2]; 2],
    gains: [f64; 2],
    max_speed: f64,
    dt: f64,
) -> Option<ReferenceStep> {
    let command = rotating_location_command(c, phase_vectors, gains, max_speed)?;
    advance_reference(c, command, max_speed, dt)
}

fn advance_reference(
    c: Complex64,
    command: EffectCommand,
    max_speed: f64,
    dt: f64,
) -> Option<ReferenceStep> {
    use crate::model_io::{location_frame, marked_repelling_multiplier};
    if !dt.is_finite() || dt <= 0.0 || max_speed * dt > 0.01 {
        return None;
    }
    let mut step = ReferenceStep {
        command,
        end: [c.re, c.im],
        measured: None,
    };
    if !step.command.available {
        return Some(step);
    }
    let [e1, e2] = location_frame(c, &Default::default())?;
    let [x, y] = step.command.velocity;
    let end = c + dt * (e1 * x + e2 * y);
    // A straight microstep cannot cross the principal square-root cut.
    if c.im.signum() != end.im.signum() {
        let crossing = c.re + (end.re - c.re) * c.im / (c.im - end.im);
        if crossing >= 0.25 {
            return Some(step);
        }
    }
    if let (Some(start), Some(finish), Some(_)) = (
        marked_repelling_multiplier(c),
        marked_repelling_multiplier(end),
        location_frame(end, &Default::default()),
    ) {
        let delta = (start / finish).ln() / dt;
        if delta.re.is_finite() && delta.im.is_finite() {
            step.end = [end.re, end.im];
            step.measured = Some([delta.re, delta.im]);
        }
    }
    Some(step)
}

pub fn location_command(
    c: num_complex::Complex64,
    phases: [f64; 2],
    gains: [f64; 2],
    max_speed: f64,
) -> Option<EffectCommand> {
    command(response_rows(c), phases, gains, max_speed)
}

pub fn rotating_location_command(
    c: Complex64,
    phase_vectors: [[f64; 2]; 2],
    gains: [f64; 2],
    max_speed: f64,
) -> Option<EffectCommand> {
    rotating_command(response_rows(c), phase_vectors, gains, max_speed)
}
fn response_rows(c: Complex64) -> Option<[[f64; 2]; 2]> {
    let observation =
        crate::model_io::player_location_observation(c, (0.0, 0.0), &Default::default());
    (observation[8] == 1.0).then_some([
        [observation[4], observation[5]],
        [observation[6], observation[7]],
    ])
}

#[derive(Clone, Debug, Serialize)]
pub struct EffectCommand {
    pub requested: [f64; 2],
    /// Velocity in the same metric-orthonormal frame as the response rows.
    pub velocity: [f64; 2],
    /// Instantaneous reference response after applying the speed budget.
    pub achievable: [f64; 2],
    pub available: bool,
    pub limited: bool,
}

pub fn command(
    rows: Option<[[f64; 2]; 2]>,
    phases: [f64; 2],
    gains: [f64; 2],
    max_speed: f64,
) -> Option<EffectCommand> {
    if !valid_gains(gains) || phases.iter().any(|v| !v.is_finite()) {
        return None;
    }
    solve(
        rows,
        [
            phases[0].clamp(-1.0, 1.0) * gains[0],
            phases[1].clamp(-1.0, 1.0) * gains[1],
        ],
        max_speed,
    )
}

/// Rotating vectors feed both effect destinations from each source.
/// Each vector is supplied as cosine and sine, with a unit-disk bound.
pub fn rotating_command(
    rows: Option<[[f64; 2]; 2]>,
    phase_vectors: [[f64; 2]; 2],
    gains: [f64; 2],
    max_speed: f64,
) -> Option<EffectCommand> {
    if !valid_gains(gains)
        || phase_vectors.iter().any(|[x, y]| {
            let norm = x.hypot(*y);
            !norm.is_finite() || norm > 1.0 + 1e-12
        })
    {
        return None;
    }
    let [[sx, sy], [tx, ty]] = phase_vectors;
    solve(
        rows,
        [sx * gains[0] + tx * gains[1], sy * gains[0] + ty * gains[1]],
        max_speed,
    )
}

fn valid_gains(gains: [f64; 2]) -> bool {
    gains.iter().all(|v| (0.0..=1.0).contains(v))
}

fn solve(
    rows: Option<[[f64; 2]; 2]>,
    requested: [f64; 2],
    max_speed: f64,
) -> Option<EffectCommand> {
    if !max_speed.is_finite() || max_speed < 0.0 {
        return None;
    }
    let mut effect = EffectCommand {
        requested,
        velocity: [0.0; 2],
        achievable: [0.0; 2],
        available: false,
        limited: false,
    };
    let Some([[a, b], [c, d]]) = rows else {
        return Some(effect);
    };
    let determinant = a * d - b * c;
    let row_norm_product = a.hypot(b) * c.hypot(d);
    if !determinant.is_finite() || determinant.abs() <= 1e-12 * row_norm_product {
        return Some(effect);
    }
    let [scale, turn] = requested;
    let x = (d * scale - b * turn) / determinant;
    let y = (a * turn - c * scale) / determinant;
    let speed = x.hypot(y);
    if !speed.is_finite() {
        return Some(effect);
    }
    let fraction = if speed > max_speed {
        max_speed / speed
    } else {
        1.0
    };
    effect.velocity = [x * fraction, y * fraction];
    effect.achievable = [scale * fraction, turn * fraction];
    effect.available = true;
    effect.limited = fraction < 1.0;
    Some(effect)
}

/// Request the drive needed to reach the desired velocity in one Physics tick.
/// The ordinary throttle limit clips the acceleration when the target is unreachable.
pub fn tracking_controls(
    c: Complex64,
    velocity: [f64; 2],
    command: &EffectCommand,
    dt: f64,
    config: &crate::manifold::ManifoldConfig,
) -> Option<crate::controls::MotionControls> {
    use crate::controls::{MAX_DRIVE_FORCE, MotionControls};
    use crate::manifold::{
        apply_generalized_force, geodesic_acceleration, induced_metric, potential_force, wall_force,
    };

    if !command.available
        || !dt.is_finite()
        || dt <= 0.0
        || velocity.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let [e1, e2] = crate::model_io::location_frame(c, config)?;
    let [x, y] = command.velocity;
    let target = e1 * x + e2 * y;
    let v = (velocity[0], velocity[1]);
    let mut controls = MotionControls::default();
    let potential = potential_force(c, config).ok()?;
    let wall = wall_force(c, config).ok()?;
    let drag = controls.friction_covector(v, c, config).ok()?;
    let passive_force = (potential.0 + wall.0 + drag.0, potential.1 + wall.1 + drag.1);
    let (ax, ay) = apply_generalized_force(passive_force, c, config).ok()?;
    let (gx, gy) = geodesic_acceleration(v, c, config).ok()?;
    let hold = -Complex64::new(v.0, v.1) / dt - Complex64::new(ax - gx, ay - gy);
    let desired = target / dt;
    let [[g00, g01], [g10, g11]] = induced_metric(c, config).ok()?;
    let inner = |a: Complex64, b: Complex64| {
        a.re * (g00 * b.re + g01 * b.im) + a.im * (g10 * b.re + g11 * b.im)
    };
    let budget = MAX_DRIVE_FORCE * MAX_DRIVE_FORCE;
    let mut drive = hold + desired;
    let desired_norm = inner(desired, desired);
    if inner(drive, drive) > budget && desired_norm > 0.0 {
        // Find the largest feasible fraction of the full effect vector.
        let mut low = (-inner(hold, desired) / desired_norm).clamp(0.0, 1.0);
        if inner(hold + low * desired, hold + low * desired) <= budget {
            let mut high = 1.0;
            for _ in 0..40 {
                let midpoint = (low + high) / 2.0;
                let candidate = hold + midpoint * desired;
                if inner(candidate, candidate) <= budget {
                    low = midpoint;
                } else {
                    high = midpoint;
                }
            }
            drive = hold + low * desired;
        }
    }
    let magnitude = inner(drive, drive).sqrt();
    if !magnitude.is_finite() {
        return None;
    }
    if magnitude > 0.0 {
        let unit = drive / drive.norm();
        controls.direction = [unit.re, unit.im];
        controls.throttle = (magnitude / MAX_DRIVE_FORCE).min(1.0);
    }
    Some(controls)
}

/// Candidate evidence from four seconds of canonical band envelopes ending
/// at the current tick. Each row contains relative envelope variation and
/// the normalized spectral power near each of the two nominated tempos.
pub const ATTACK_BAND_WINDOW: usize =
    (4 * crate::controller::SAMPLE_RATE).div_ceil(crate::controller::HOP_LENGTH);

#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RelationshipCandidate {
    pub modes: [u64; 2],
    pub tempos: [f64; 2],
    pub coefficients: [u32; 2],
    pub confidence: [f64; 2],
    pub frequency_residual: f64,
    pub phase_variance: f64,
}

/// Combine a CycleBank nomination with independent band-policy evidence.
/// The band pair is returned alongside the inputs so inference can bind
/// exactly the sources that justified its decision.
pub fn relationship_rank_input(
    confidence: [f64; 2],
    residual: f64,
    variance: f64,
    coefficients: [u32; 2],
    evidence: [[f32; 3]; 6],
    scores: [f32; 37],
) -> Option<([usize; 2], [f32; 10])> {
    if [confidence[0], confidence[1], residual, variance]
        .iter()
        .any(|value| !value.is_finite())
        || evidence.iter().flatten().any(|value| !value.is_finite())
        || scores.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let mut best = 1;
    for (index, &score) in scores[..36].iter().enumerate() {
        if index / 6 != index % 6 && score > scores[best] {
            best = index;
        }
    }
    let [a, b] = [best / 6, best % 6];
    Some((
        [a, b],
        [
            confidence[0] as f32,
            confidence[1] as f32,
            residual as f32,
            variance as f32,
            coefficients[0] as f32,
            coefficients[1] as f32,
            scores[best] - scores[36],
            evidence[a][1],
            evidence[b][2],
            evidence[a][0].min(evidence[b][0]),
        ],
    ))
}

/// Nominations from the current causal bank. Sort each pair from slower to
/// faster, preserving the matching coefficients of the generalized phase.
pub fn relationship_candidates(bank: &crate::cycle_bank::CycleBank) -> Vec<RelationshipCandidate> {
    let modes = bank.modes();
    bank.latest_relations()
        .into_iter()
        .filter_map(|relation| {
            let eligible = |id| {
                modes.iter().find(|mode| {
                    mode.id == id && mode.missing_observations == 0 && mode.confidence >= 0.8
                })
            };
            let mut pair = [eligible(relation.i_id)?, eligible(relation.j_id)?];
            let mut coefficients = [relation.m, relation.n];
            if coefficients[0] == coefficients[1] {
                return None;
            }
            if pair[0].frequency_hz > pair[1].frequency_hz {
                pair.swap(0, 1);
                coefficients.swap(0, 1);
            }
            Some(RelationshipCandidate {
                modes: pair.map(|mode| mode.id),
                tempos: pair.map(|mode| mode.frequency_hz),
                coefficients,
                confidence: pair.map(|mode| mode.confidence),
                frequency_residual: relation.freq_residual,
                phase_variance: relation.phase_stability,
            })
        })
        .collect()
}

pub fn attack_band_evidence(window: &[[f64; 6]], tempos: [f64; 2]) -> Option<[[f32; 3]; 6]> {
    let window = window.get(window.len().checked_sub(ATTACK_BAND_WINDOW)?..)?;
    let dt = crate::controller::HOP_LENGTH as f64 / crate::controller::SAMPLE_RATE as f64;
    if tempos
        .iter()
        .any(|&hz| !(hz.is_finite() && hz > 0.0 && hz * dt < 0.5))
        || window
            .iter()
            .flatten()
            .any(|&value| !value.is_finite() || value < 0.0)
    {
        return None;
    }
    let count = window.len() as f64;
    let mut means = [0.0; 6];
    for frame in window {
        for (mean, &value) in means.iter_mut().zip(frame) {
            *mean += value / count;
        }
    }
    let mut energy = [0.0; 6];
    let mut projections = [[(0.0, 0.0); 2]; 6];
    for (index, frame) in window.iter().enumerate() {
        let bases = tempos.map(|hz| (std::f64::consts::TAU * hz * dt * index as f64).sin_cos());
        for (band, (&value, mean)) in frame.iter().zip(means).enumerate() {
            let centered = value - mean;
            energy[band] += centered * centered;
            for ((sine, cosine), (s, c)) in projections[band].iter_mut().zip(bases) {
                *sine += centered * s;
                *cosine += centered * c;
            }
        }
    }
    let strongest = energy.into_iter().fold(0.0, f64::max);
    if strongest <= 1e-16 {
        return None;
    }
    Some(std::array::from_fn(|band| {
        let [first, second] = projections[band].map(|(s, c)| {
            (2.0 * (s * s + c * c) / (count * energy[band]).max(1e-16)).min(1.0) as f32
        });
        [(energy[band] / strongest).sqrt() as f32, first, second]
    }))
}

/// Phase evidence for one bound, sharply attacking source. The caller supplies
/// the current causal band envelope and the nominal frequency of the binding.
pub struct AttackClock {
    nominal_period: f64,
    period: f64,
    history: std::collections::VecDeque<(f64, f64)>,
    started_at: Option<f64>,
    last_attack: Option<f64>,
}

impl AttackClock {
    pub fn new(nominal_frequency: f64) -> Option<Self> {
        let nominal_period = nominal_frequency.recip();
        (nominal_period.is_finite() && nominal_period > 0.0).then(|| Self {
            nominal_period,
            period: nominal_period,
            history: Default::default(),
            started_at: None,
            last_attack: None,
        })
    }

    /// Returns phase in radians and frequency in Hz while the attack is recent.
    pub fn observe(&mut self, time: f64, amplitude: f64) -> Option<(f64, f64)> {
        if !time.is_finite() || !amplitude.is_finite() || amplitude < 0.0 {
            return None;
        }
        if let Some(&(previous_time, previous_amplitude)) = self.history.back() {
            if time <= previous_time || time - previous_time > self.nominal_period {
                self.history.clear();
                self.last_attack = None;
                self.period = self.nominal_period;
                self.started_at = None;
            } else if self.started_at.is_some_and(|start| time - start >= 2.0) {
                let threshold = 0.32
                    * self
                        .history
                        .iter()
                        .map(|&(_, level)| level)
                        .fold(0.0, f64::max);
                if previous_amplitude <= threshold && amplitude > threshold {
                    let fraction =
                        (threshold - previous_amplitude) / (amplitude - previous_amplitude);
                    let crossing = previous_time + fraction * (time - previous_time);
                    let interval = self
                        .last_attack
                        .map_or(f64::INFINITY, |last| crossing - last);
                    if interval >= 0.55 * self.nominal_period {
                        self.period = if interval <= 1.45 * self.nominal_period {
                            interval
                        } else {
                            self.nominal_period
                        };
                        self.last_attack = Some(crossing);
                    }
                }
            }
        }
        self.started_at.get_or_insert(time);
        while self
            .history
            .front()
            .is_some_and(|&(start, _)| time - start >= 2.0)
        {
            self.history.pop_front();
        }
        self.history.push_back((time, amplitude));
        let age = time - self.last_attack?;
        (age <= 1.45 * self.nominal_period).then(|| {
            (
                std::f64::consts::TAU * age / self.period,
                self.period.recip(),
            )
        })
    }
}

/// Evaluate a binding's fixed relationship on the current causal source phases.
/// Missing sources produce no observation. A frequency slip does not change
/// the chosen ratio or discard the observation while both phases are available.
pub fn relationship_source(phases: [Option<f64>; 2], coefficients: [u32; 2]) -> Option<[f64; 2]> {
    let [first, second] = phases;
    let [m, n] = coefficients;
    let (first, second) = (first?, second?);
    if m == 0 || n == 0 || !first.is_finite() || !second.is_finite() {
        return None;
    }
    let phase = crate::cycle_bank::pair_phase(first, second, m, n);
    phase.is_finite().then(|| [phase.cos(), phase.sin()])
}

/// Flatten the turn component as the pair moves away from a held reference.
/// The same coefficient applies to both contributions, preserving superposition.
pub fn relationship_shaped_location_command(
    c: Complex64,
    phase_vectors: [[f64; 2]; 2],
    gains: [f64; 2],
    max_speed: f64,
    shape: RelationshipShape,
) -> Option<EffectCommand> {
    let flattening = shape.flattening()?;
    let shaped = phase_vectors.map(|[scale, turn]| [scale, turn * flattening]);
    rotating_location_command(c, shaped, gains, max_speed)
}

#[derive(Clone, Copy, Debug, serde::Deserialize)]
pub struct RelationshipShape {
    pub phases: [Option<f64>; 2],
    pub coefficients: [u32; 2],
    pub reference_phase: f64,
    pub depth: f64,
}

impl RelationshipShape {
    pub fn flattening(self) -> Option<f64> {
        if !(0.0..=1.0).contains(&self.depth) || !self.reference_phase.is_finite() {
            return None;
        }
        let [x, y] = relationship_source(self.phases, self.coefficients)?;
        let (sin, cos) = self.reference_phase.sin_cos();
        let agreement = (x * cos + y * sin).clamp(-1.0, 1.0);
        Some(1.0 - self.depth * (1.0 - agreement) / 2.0)
    }
}

#[derive(Debug, Serialize)]
pub struct PhysicsStep {
    pub command: EffectCommand,
    pub end: [f64; 2],
    pub velocity: [f64; 2],
    pub throttle: f64,
    pub geometry_limited: bool,
}

/// Execute one fixed-binding step using the same bounded Physics as the Player.
pub fn physics_step(
    c: Complex64,
    velocity: [f64; 2],
    phases: [f64; 2],
    gains: [f64; 2],
    max_speed: f64,
    dt: f64,
) -> Result<Option<PhysicsStep>, String> {
    integrate_effect_command(
        c,
        velocity,
        location_command(c, phases, gains, max_speed),
        dt,
    )
}

pub fn rotating_physics_step(
    c: Complex64,
    velocity: [f64; 2],
    vectors: [[f64; 2]; 2],
    gains: [f64; 2],
    max_speed: f64,
    dt: f64,
) -> Result<Option<PhysicsStep>, String> {
    integrate_effect_command(
        c,
        velocity,
        rotating_location_command(c, vectors, gains, max_speed),
        dt,
    )
}

fn integrate_effect_command(
    c: Complex64,
    velocity: [f64; 2],
    command: Option<EffectCommand>,
    dt: f64,
) -> Result<Option<PhysicsStep>, String> {
    let config = crate::manifold::ManifoldConfig::default();
    let Some(command) = command else {
        return Ok(None);
    };
    advance_effect_command(c, velocity, command, dt, &config, available_segment)
}

/// Retry a smaller command from the same start if its endpoint cannot support
/// the current multiplier and chart. Every accepted result is a Physics step.
fn advance_effect_command(
    c: Complex64,
    velocity: [f64; 2],
    command: EffectCommand,
    dt: f64,
    config: &crate::manifold::ManifoldConfig,
    available: fn(Complex64, Complex64, &crate::manifold::ManifoldConfig) -> bool,
) -> Result<Option<PhysicsStep>, String> {
    for fraction in [1.0, 0.5, 0.25, 0.0] {
        let mut trial = command.clone();
        trial.velocity = command.velocity.map(|value| fraction * value);
        trial.achievable = command.achievable.map(|value| fraction * value);
        trial.limited |= fraction < 1.0;
        let Some(controls) = tracking_controls(c, velocity, &trial, dt, config) else {
            return Ok(None);
        };
        let (end, v, _) = crate::controls::integrate_motion_controls(
            c,
            (velocity[0], velocity[1]),
            &controls,
            dt,
            config,
        )?;
        if !available(c, end, config) {
            continue;
        }
        // Reserve one tick of inertial travel. This keeps the next target
        // from having to stop exactly at the edge of a regular chart.
        let coast = end + dt * Complex64::new(v.0, v.1);
        if available(end, coast, config) {
            return Ok(Some(PhysicsStep {
                command: trial,
                end: [end.re, end.im],
                velocity: [v.0, v.1],
                throttle: controls.throttle,
                geometry_limited: fraction < 1.0,
            }));
        }
    }
    Ok(None)
}

fn available_segment(
    start: Complex64,
    end: Complex64,
    config: &crate::manifold::ManifoldConfig,
) -> bool {
    if end.im.signum() != start.im.signum() {
        let crossing = start.re + (end.re - start.re) * start.im / (start.im - end.im);
        if crossing >= 0.25 {
            return false;
        }
    }
    crate::model_io::player_location_observation(end, (0.0, 0.0), config)[8] == 1.0
}

pub const GAIN_WINDOW_TICKS: usize = 32;

/// Pack tick-major signed phase samples into two source-major model windows.
pub fn gain_window(samples: &[[f64; 2]]) -> Option<Vec<f32>> {
    if samples.len() != GAIN_WINDOW_TICKS
        || samples
            .iter()
            .flatten()
            .any(|sample| !sample.is_finite() || sample.abs() > 0.00075)
    {
        return None;
    }
    Some(
        (0..2)
            .flat_map(|source| {
                samples
                    .iter()
                    .map(move |tick| (tick[source] * 1000.0) as f32)
            })
            .collect(),
    )
}

/// An explicit source selection scoped to one continuous analysis stream.
pub struct FixedSourceBinding {
    generation: u64,
    ids: [Option<u64>; 2],
    frequencies: [f64; 2],
    continuity: [Continuity; 2],
    last_continuity_time: Option<f64>,
}

impl FixedSourceBinding {
    pub fn bind(bank: &crate::cycle_bank::CycleBank, ids: [u64; 2]) -> Option<Self> {
        if ids[0] == ids[1] {
            return None;
        }
        let mut binding = Self::bind_solo(bank, ids[0])?;
        binding.add_second(bank, ids[1]).then_some(binding)
    }

    pub fn bind_solo(bank: &crate::cycle_bank::CycleBank, id: u64) -> Option<Self> {
        let generation = bank.binding_generation()?;
        let frequency = Self::trusted_frequency(bank, id)?;
        Some(Self {
            generation,
            ids: [Some(id), None],
            frequencies: [frequency, 0.0],
            continuity: Default::default(),
            last_continuity_time: None,
        })
    }

    pub fn add_second(&mut self, bank: &crate::cycle_bank::CycleBank, id: u64) -> bool {
        if self.ids[1].is_some()
            || self.ids[0] == Some(id)
            || bank.binding_generation() != Some(self.generation)
        {
            return false;
        }
        let Some(frequency) = Self::trusted_frequency(bank, id) else {
            return false;
        };
        self.attach_second(id, frequency);
        true
    }

    fn attach_second(&mut self, id: u64, frequency: f64) {
        self.ids[1] = Some(id);
        self.frequencies[1] = frequency;
        self.continuity[1].replacement_time = self.last_continuity_time;
    }

    fn trusted_frequency(bank: &crate::cycle_bank::CycleBank, id: u64) -> Option<f64> {
        bank.modes()
            .iter()
            .find(|mode| mode.id == id && trusted_mode(mode))
            .map(|mode| mode.frequency_hz)
    }

    /// Prepare one model decision for a missing role, after three consistent
    /// observations of a single plausible replacement.
    pub fn update_continuity(
        &mut self,
        bank: &crate::cycle_bank::CycleBank,
        time: f64,
    ) -> [Option<ContinuityProposal>; 2] {
        if bank.binding_generation() != Some(self.generation) || !time.is_finite() {
            return [None, None];
        }
        self.update_continuity_for_modes(&bank.modes(), time)
    }

    fn update_continuity_for_modes(
        &mut self,
        modes: &[crate::cycle_bank::CycleMode],
        time: f64,
    ) -> [Option<ContinuityProposal>; 2] {
        if self
            .last_continuity_time
            .is_some_and(|previous| time <= previous)
        {
            return [None, None];
        }
        self.last_continuity_time = Some(time);
        std::array::from_fn(|slot| {
            let bound_id = self.ids[slot]?;
            let nominal = self.frequencies[slot];
            let state = &mut self.continuity[slot];
            state.proposed = None;
            let trusted = |mode: &&crate::cycle_bank::CycleMode| trusted_mode(mode);
            let matches = |mode: &&crate::cycle_bank::CycleMode| {
                trusted(mode) && (mode.frequency_hz - nominal).abs() <= 0.08
            };
            if let Some(mode) = modes
                .iter()
                .filter(matches)
                .find(|mode| mode.id == bound_id)
            {
                if state.missing_since.take().is_some() {
                    state.replacement_time = Some(time);
                }
                state.last = Some((mode.phase, mode.frequency_hz, time));
                state.pending = None;
                return None;
            }
            let (phase, hz, last_time) = state.last?;
            state.missing_since.get_or_insert(last_time);
            let predicted = phase + std::f64::consts::TAU * hz * (time - last_time);
            let phase_error = |mode: &crate::cycle_bank::CycleMode| {
                let diff = mode.phase - predicted;
                diff.sin().atan2(diff.cos()).abs()
            };
            let mut plausible = modes
                .iter()
                .filter(matches)
                .filter(|mode| !self.ids.contains(&Some(mode.id)) && phase_error(mode) <= 0.5);
            let Some(candidate) = plausible.next().filter(|_| plausible.next().is_none()) else {
                state.pending = None;
                return None;
            };
            let count = state
                .pending
                .filter(|(id, _)| *id == candidate.id)
                .map_or(1, |(_, count)| count.saturating_add(1));
            state.pending = Some((candidate.id, count));
            if count < 3 {
                return None;
            }
            let mut features = [[0.0, 0.45, 3.1, 0.0]; 3];
            let mut alternatives: Vec<_> = modes
                .iter()
                .filter(trusted)
                .filter(|mode| !self.ids.contains(&Some(mode.id)) && mode.id != candidate.id)
                .collect();
            alternatives.sort_by(|a, b| {
                (a.frequency_hz - nominal)
                    .abs()
                    .total_cmp(&(b.frequency_hz - nominal).abs())
            });
            for (row, mode) in features
                .iter_mut()
                .zip(std::iter::once(candidate).chain(alternatives))
            {
                *row = [
                    mode.confidence as f32,
                    (mode.frequency_hz - nominal).abs() as f32,
                    phase_error(mode) as f32,
                    0.0,
                ];
            }
            let correction = predicted - candidate.phase;
            state.proposed = Some((candidate.id, correction.sin().atan2(correction.cos())));
            Some(ContinuityProposal {
                id: candidate.id,
                features,
            })
        })
    }

    pub fn accept_replacement(&mut self, slot: usize, id: u64) -> bool {
        if self.ids.contains(&Some(id)) {
            return false;
        }
        let Some(state) = self.continuity.get_mut(slot) else {
            return false;
        };
        let Some((_, correction)) = state.proposed.filter(|(proposed, _)| *proposed == id) else {
            return false;
        };
        state.proposed = None;
        let phase_origin = state.phase_origin + correction;
        state.phase_origin = phase_origin.sin().atan2(phase_origin.cos());
        state.replacement_time = self.last_continuity_time;
        state.last = None;
        state.missing_since = None;
        self.ids[slot] = Some(id);
        state.pending = None;
        true
    }
    /// Apply this gain only to the emitted gesture, leaving musical evidence intact.
    pub fn replacement_gains(&self) -> [f64; 2] {
        const FADE_SECONDS: f64 = 0.15;
        const DROPOUT_FADE_SECONDS: f64 = 0.08;
        std::array::from_fn(|slot| {
            if self.ids[slot].is_none() {
                return 0.0;
            }
            let state = &self.continuity[slot];
            let fade = |fraction: f64| {
                let fraction = fraction.clamp(0.0, 1.0);
                fraction * fraction * (3.0 - 2.0 * fraction)
            };
            let Some(now) = self.last_continuity_time else {
                return 1.0;
            };
            let entering = state
                .replacement_time
                .map_or(1.0, |start| fade((now - start) / FADE_SECONDS));
            let leaving = state.missing_since.map_or(1.0, |start| {
                1.0 - fade((now - start) / DROPOUT_FADE_SECONDS)
            });
            entering * leaving
        })
    }

    /// Briefly extrapolate missing phases for the fading gesture only.
    pub fn display_phases(&self, bank: &crate::cycle_bank::CycleBank) -> Option<[Option<f64>; 2]> {
        Some(self.with_dropout_display(self.phases(bank)?))
    }

    fn with_dropout_display(&self, phases: [Option<f64>; 2]) -> [Option<f64>; 2] {
        let gains = self.replacement_gains();
        std::array::from_fn(|slot| {
            phases[slot].or_else(|| {
                let state = &self.continuity[slot];
                state.missing_since?;
                if gains[slot] <= 0.0 {
                    return None;
                }
                let (phase, hz, last_time) = state.last?;
                let now = self.last_continuity_time?;
                Some(phase + state.phase_origin + std::f64::consts::TAU * hz * (now - last_time))
            })
        })
    }

    /// A new interpretation can start after all bound roles have been absent for a second.
    pub fn can_rebind(&self, bank: &crate::cycle_bank::CycleBank, time: f64) -> bool {
        self.phases(bank)
            .is_some_and(|phases| phases.iter().all(Option::is_none))
            && self.ids.iter().zip(&self.continuity).all(|(id, state)| {
                id.is_none() || state.missing_since.is_some_and(|since| time - since >= 1.0)
            })
    }

    pub fn fade_in(&mut self, time: f64) {
        for (id, state) in self.ids.iter().zip(&mut self.continuity) {
            if id.is_some() {
                state.replacement_time = Some(time);
            }
        }
    }

    pub fn phases(&self, bank: &crate::cycle_bank::CycleBank) -> Option<[Option<f64>; 2]> {
        Some(self.phase_rates(bank)?.map(|sample| sample.map(|(phase, _)| phase)))
    }

    /// Current display phase and causal frequency in Hz for each bound role.
    pub fn display_phase_rates(
        &self,
        bank: &crate::cycle_bank::CycleBank,
    ) -> Option<[Option<(f64, f64)>; 2]> {
        let observed = self.phase_rates(bank)?;
        let phases = self.with_dropout_display(observed.map(|sample| sample.map(|(phase, _)| phase)));
        Some(std::array::from_fn(|slot| {
            observed[slot].or_else(|| {
                let (_, hz, _) = self.continuity[slot].last?;
                Some((phases[slot]?, hz))
            })
        }))
    }

    fn phase_rates(&self, bank: &crate::cycle_bank::CycleBank) -> Option<[Option<(f64, f64)>; 2]> {
        if bank.binding_generation()? != self.generation {
            return None;
        }
        let modes = bank.modes();
        Some(std::array::from_fn(|slot| {
            modes
                .iter()
                .find(|mode| {
                    Some(mode.id) == self.ids[slot]
                        && trusted_mode(mode)
                        && (mode.frequency_hz - self.frequencies[slot]).abs() <= 0.08
                })
                .map(|mode| (mode.phase + self.continuity[slot].phase_origin, mode.frequency_hz))
        }))
    }
}

#[derive(Default)]
struct Continuity {
    last: Option<(f64, f64, f64)>,
    pending: Option<(u64, u32)>,
    proposed: Option<(u64, f64)>,
    phase_origin: f64,
    replacement_time: Option<f64>,
    missing_since: Option<f64>,
}

#[derive(Serialize)]
pub struct ContinuityProposal {
    pub id: u64,
    pub features: [[f32; 4]; 3],
}
fn trusted_mode(mode: &crate::cycle_bank::CycleMode) -> bool {
    mode.confidence >= 0.8
        && mode.missing_observations == 0
        && mode.phase.is_finite()
        && mode.frequency_hz.is_finite()
        && mode.frequency_hz > 0.0
}

#[derive(Serialize)]
pub struct RoleCandidate {
    pub id: u64,
    pub hz: f64,
    pub features: [f32; 5],
}

/// Causal evidence for ranking an initial role. Reset on stream boundaries.
#[derive(Default)]
pub struct RoleCandidates {
    starts: std::collections::HashMap<u64, f64>,
    generation: Option<u64>,
}

impl RoleCandidates {
    pub fn observe(
        &mut self,
        bank: &crate::cycle_bank::CycleBank,
        time: f64,
    ) -> Vec<RoleCandidate> {
        let generation = bank.binding_generation();
        if self.generation != generation {
            self.starts.clear();
            self.generation = generation;
        }
        let mut next = std::collections::HashMap::new();
        let candidates = bank
            .modes()
            .iter()
            .filter(|mode| trusted_mode(mode))
            .map(|mode| {
                let start = self.starts.get(&mode.id).copied().unwrap_or(time);
                next.insert(mode.id, start);
                RoleCandidate {
                    id: mode.id,
                    hz: mode.frequency_hz,
                    features: [
                        mode.confidence as f32,
                        mode.frequency_hz.ln() as f32,
                        (mode.frequency_uncertainty * 100.0).ln_1p() as f32,
                        (mode.age as f64).ln_1p() as f32,
                        (time - start).clamp(0.0, 4.0) as f32,
                    ],
                }
            })
            .collect();
        self.starts = next;
        candidates
    }
}

#[cfg(test)]
mod continuity_tests {
    use super::*;
    use crate::cycle_bank::CycleMode;

    fn mode(id: u64, phase: f64) -> CycleMode {
        CycleMode {
            id,
            phase,
            frequency_hz: 1.0,
            strength: 0.8,
            confidence: 0.95,
            channel_support: 1.0,
            age: 10,
            missing_observations: 0,
            frequency_slope: 0.0,
            frequency_uncertainty: 0.0,
        }
    }

    #[test]
    fn adding_second_role_preserves_solo_phase_and_fades_in() {
        let mut binding = FixedSourceBinding {
            generation: 1,
            ids: [Some(1), None],
            frequencies: [1.0, 0.0],
            continuity: Default::default(),
            last_continuity_time: Some(1.0),
        };
        binding.continuity[0].phase_origin = -0.25;
        assert_eq!(binding.replacement_gains(), [1.0, 0.0]);

        binding.attach_second(2, 2.0);
        assert_eq!(binding.ids, [Some(1), Some(2)]);
        assert_eq!(binding.continuity[0].phase_origin, -0.25);
        assert_eq!(binding.replacement_gains(), [1.0, 0.0]);

        binding.last_continuity_time = Some(1.075);
        let [solo, added] = binding.replacement_gains();
        assert_eq!(solo, 1.0);
        assert!((added - 0.5).abs() < 1e-12);
    }

    #[test]
    fn dropout_fades_display_and_recovers_same_role() {
        let mut binding = FixedSourceBinding {
            generation: 0,
            ids: [Some(1), None],
            frequencies: [1.0, 0.0],
            continuity: Default::default(),
            last_continuity_time: None,
        };
        binding.update_continuity_for_modes(&[mode(1, 0.0)], 0.0);
        binding.update_continuity_for_modes(&[], 0.04);
        assert_eq!(binding.replacement_gains(), [0.5, 0.0]);
        assert_eq!(
            binding.with_dropout_display([None, None]),
            [Some(std::f64::consts::TAU * 0.04), None]
        );
        binding.update_continuity_for_modes(&[], 0.09);
        assert_eq!(binding.with_dropout_display([None, None]), [None, None]);

        binding.update_continuity_for_modes(&[mode(1, 0.8)], 0.1);
        assert_eq!(binding.ids, [Some(1), None]);
        assert_eq!(
            binding.with_dropout_display([Some(0.8), None]),
            [Some(0.8), None]
        );
        assert_eq!(binding.replacement_gains(), [0.0, 0.0]);
        binding.update_continuity_for_modes(&[mode(1, 1.0)], 0.26);
        assert_eq!(binding.replacement_gains(), [1.0, 0.0]);
    }

    #[test]
    fn continuity_requires_distinct_unambiguous_observations_and_the_proposed_id() {
        let mut binding = FixedSourceBinding {
            generation: 0,
            ids: [Some(1), Some(2)],
            frequencies: [1.0, 2.0],
            continuity: Default::default(),
            last_continuity_time: None,
        };
        binding.update_continuity_for_modes(&[mode(1, 0.0)], 0.0);
        let update = |binding: &mut FixedSourceBinding, time, ambiguous| {
            let mut modes = vec![mode(3, std::f64::consts::TAU * time + 0.25)];
            if ambiguous {
                modes.push(mode(4, std::f64::consts::TAU * time));
            }
            binding.update_continuity_for_modes(&modes, time)[0]
                .as_ref()
                .map(|p| p.id)
        };
        assert_eq!(update(&mut binding, 0.1, false), None);
        assert_eq!(update(&mut binding, 0.1, false), None);
        assert_eq!(update(&mut binding, 0.2, true), None);
        assert_eq!(update(&mut binding, 0.3, false), None);
        assert_eq!(update(&mut binding, 0.4, false), None);
        assert_eq!(update(&mut binding, 0.5, false), Some(3));
        assert!(!binding.accept_replacement(0, 2));
        assert!(binding.accept_replacement(0, 3));
        assert_eq!(binding.ids, [Some(3), Some(2)]);
        assert!((binding.continuity[0].phase_origin + 0.25).abs() < 1e-12);
        assert!(!binding.accept_replacement(0, 3));
        assert_eq!(binding.replacement_gains(), [0.0, 1.0]);
        update(&mut binding, 0.575, false);
        assert!((binding.replacement_gains()[0] - 0.5).abs() < 1e-12);
        update(&mut binding, 0.66, false);
        assert_eq!(binding.replacement_gains(), [1.0, 1.0]);
    }
}

/// Establish a coherent reference over two seconds of causal phase evidence.
/// Once armed, preserve that reference through drift and hold shape through gaps.
pub struct RelationshipArticulation {
    coefficients: [u32; 2],
    depth: f64,
    requested_depth: f64,
    reference: Option<[f64; 2]>,
    recent: std::collections::VecDeque<[f64; 2]>,
    deviation: f64,
    evidence_weight: f64,
    missing_ticks: usize,
}

/// Pair observed deviation with a lesson target for a fully opposed phase.
/// Zero deviation requests unit flattening at every depth.
pub fn relationship_depth_probes(deviation: [f64; 16], full_slip_floor: f64) -> Option<[f32; 32]> {
    if !(0.0..=1.0).contains(&full_slip_floor)
        || deviation.iter().any(|value| !(0.0..=1.0).contains(value))
    {
        return None;
    }
    let mut probes = [0.0; 32];
    for (pair, value) in probes.chunks_exact_mut(2).zip(deviation) {
        pair[0] = value as f32;
        pair[1] = (1.0 - (1.0 - full_slip_floor) * value) as f32;
    }
    Some(probes)
}

impl RelationshipArticulation {
    const WINDOW: usize = (2 * crate::controller::SAMPLE_RATE + crate::controller::HOP_LENGTH - 1)
        / crate::controller::HOP_LENGTH;
    const DROPOUT_GRACE_TICKS: usize = 3;
    const FADE_TICKS: usize =
        (crate::controller::SAMPLE_RATE / 4).div_ceil(crate::controller::HOP_LENGTH);

    pub fn new(coefficients: [u32; 2], depth: f64) -> Option<Self> {
        if coefficients.contains(&0) || !(0.0..=1.0).contains(&depth) {
            return None;
        }
        Some(Self {
            coefficients,
            depth,
            requested_depth: depth,
            reference: None,
            recent: std::collections::VecDeque::with_capacity(Self::WINDOW),
            deviation: 0.0,
            evidence_weight: 1.0,
            missing_ticks: 0,
        })
    }

    pub fn update(&mut self, phases: [Option<f64>; 2]) -> f64 {
        let depth_step = 1.0 / Self::FADE_TICKS as f64;
        self.depth += (self.requested_depth - self.depth).clamp(-depth_step, depth_step);
        let Some([x, y]) = relationship_source(phases, self.coefficients) else {
            self.recent.clear();
            self.missing_ticks = self.missing_ticks.saturating_add(1);
            if self.missing_ticks > Self::DROPOUT_GRACE_TICKS {
                self.evidence_weight =
                    (self.evidence_weight - 1.0 / Self::FADE_TICKS as f64).max(0.0);
            }
            return self.flattening();
        };
        self.missing_ticks = 0;
        self.evidence_weight = (self.evidence_weight + 1.0 / Self::FADE_TICKS as f64).min(1.0);
        if let Some([rx, ry]) = self.reference {
            let agreement = (rx * x + ry * y).clamp(-1.0, 1.0);
            self.deviation = (1.0 - agreement) / 2.0;
        } else {
            if self.recent.len() == Self::WINDOW {
                self.recent.pop_front();
            }
            self.recent.push_back([x, y]);
            if self.recent.len() == Self::WINDOW {
                let [sx, sy] = self
                    .recent
                    .iter()
                    .fold([0.0, 0.0], |[sx, sy], [x, y]| [sx + x, sy + y]);
                let norm = sx.hypot(sy);
                if norm >= 0.9 * Self::WINDOW as f64 {
                    self.reference = Some([sx / norm, sy / norm]);
                    self.recent.clear();
                }
            }
        }
        self.flattening()
    }

    pub fn flattening(&self) -> f64 {
        1.0 - self.depth * self.effective_deviation()
    }

    pub fn effective_deviation(&self) -> f64 {
        self.evidence_weight * self.deviation
    }

    pub fn retarget_depth(&mut self, depth: f64) -> bool {
        if !(0.0..=1.0).contains(&depth) {
            return false;
        }
        self.requested_depth = depth;
        true
    }
}

/// Crossfade a constant excursion with the current causal RMS envelope.
pub fn envelope_excursion(base: f64, depth: f64, rms: f64) -> Option<f64> {
    if !(0.0..=1.0).contains(&base) || !(0.0..=1.0).contains(&depth) || !rms.is_finite() {
        return None;
    }
    Some(base * (1.0 - depth + depth * rms.clamp(0.0, 1.0)))
}

/// Apply a display offset after binding, keeping the causal source phase intact.
pub fn display_phase_vector(phase: Option<f64>, offset: f64) -> [f64; 2] {
    phase.map_or([0.0; 2], |value| {
        let (sin, cos) = (value + offset).sin_cos();
        [0.00075 * cos, 0.00075 * sin]
    })
}

/// Track a nearby navigation anchor through the same bounded Physics as a gesture.
/// The waypoint servo is local and requires a regular starting chart.
pub fn waypoint_physics_step(
    c: Complex64,
    velocity: [f64; 2],
    waypoint: Complex64,
    max_speed: f64,
    dt: f64,
) -> Result<Option<PhysicsStep>, String> {
    if !waypoint.norm_sqr().is_finite()
        || waypoint.norm_sqr() >= 4.0
        || !max_speed.is_finite()
        || max_speed < 0.0
    {
        return Ok(None);
    }
    let Some([e1, e2]) = crate::model_io::location_frame(c, &Default::default()) else {
        return Ok(None);
    };
    // Convert chart error to the metric-orthonormal frame before limiting speed.
    let displacement = waypoint - c;
    let y = displacement.im / e2.im;
    let x = (displacement.re - y * e2.re) / e1.re;
    let desired = [4.0 * x, 4.0 * y];
    let speed = desired[0].hypot(desired[1]);
    if !speed.is_finite() {
        return Ok(None);
    }
    let fraction = if speed > max_speed {
        max_speed / speed
    } else {
        1.0
    };
    let requested = response_rows(c).map_or([0.0; 2], |rows| {
        rows.map(|[a, b]| a * desired[0] + b * desired[1])
    });
    let command = EffectCommand {
        requested,
        velocity: desired.map(|value| value * fraction),
        achievable: requested.map(|value| value * fraction),
        available: true,
        limited: fraction < 1.0,
    };
    advance_effect_command(
        c,
        velocity,
        command,
        dt,
        &Default::default(),
        |_, end, config| crate::model_io::location_frame(end, config).is_some(),
    )
}

/// Check whether the local waypoint servo settles within a bounded rollout.
pub fn audio_waypoint_reachable(
    position: Complex64,
    velocity: [f64; 2],
    waypoint: Complex64,
) -> bool {
    use crate::controller::{HOP_LENGTH, SAMPLE_RATE};
    waypoint_reachable(
        position,
        velocity,
        waypoint,
        HOP_LENGTH as f64 / SAMPLE_RATE as f64,
        150,
    )
}

/// Rank a destination for joint gestures, requiring headroom on both axes.
pub fn joint_anchor_score(scale: f32, turn: f32) -> f32 {
    scale * turn
}

/// Local search stencil used by the anchor curriculum and live planner.
pub fn local_anchor_candidates(origin: Complex64, spacing: f64) -> impl Iterator<Item = Complex64> {
    (-5..=5).flat_map(move |x| {
        (-5..=5).map(move |y| origin + Complex64::new(f64::from(x), f64::from(y)) * spacing)
    })
}

pub fn multiscale_anchor_candidates(origin: Complex64, spacing: Option<f64>) -> Vec<Complex64> {
    let defaults = [0.0002, 0.00005, 0.0008];
    let spacings = spacing.as_ref().map_or(&defaults[..], std::slice::from_ref);
    let mut seen = std::collections::HashSet::new();
    spacings
        .iter()
        .copied()
        .filter(|value| value.is_finite() && *value > 0.0)
        .flat_map(|step| local_anchor_candidates(origin, step))
        .filter(|point| seen.insert((point.re.to_bits(), point.im.to_bits())))
        .collect()
}

pub fn waypoint_reachable(
    mut position: Complex64,
    mut velocity: [f64; 2],
    waypoint: Complex64,
    dt: f64,
    max_ticks: usize,
) -> bool {
    for _ in 0..max_ticks {
        let Ok(Some(step)) = waypoint_physics_step(position, velocity, waypoint, 0.075, dt) else {
            return false;
        };
        position = Complex64::new(step.end[0], step.end[1]);
        velocity = step.velocity;
        if (position - waypoint).norm() < 1e-7 && velocity[0].hypot(velocity[1]) < 1e-6 {
            return true;
        }
    }
    false
}

const ANCHOR_DT: f64 = crate::controller::HOP_LENGTH as f64 / crate::controller::SAMPLE_RATE as f64;
const ANCHOR_SPEED: f64 = 0.15;
const ANCHOR_TICKS: usize =
    (48 * crate::controller::SAMPLE_RATE).div_ceil(100 * crate::controller::HOP_LENGTH);
pub const ANCHOR_EFFECT_RATES: &[f64] = &[
    0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0008, 0.001, 0.0012, 0.0014, 0.0016, 0.0018,
    0.002, 0.0025, 0.003, 0.004, 0.005, 0.006,
];

fn probe_anchor(origin: Complex64, direction: [f64; 2], turn_offset: f64, amplitude: f64) -> bool {
    let mut c = origin;
    let mut v = [0.0; 2];
    for tick in 0..ANCHOR_TICKS {
        let time = tick as f64 * ANCHOR_DT;
        let ramp = (time / 0.12).min(1.0);
        let phase = std::f64::consts::TAU * 2.0 * time;
        let requested = [
            amplitude * ramp * direction[0] * phase.sin(),
            amplitude * ramp * direction[1] * (phase + turn_offset).sin(),
        ];
        let Ok(Some(step)) = physics_step(c, v, requested, [1.0; 2], ANCHOR_SPEED, ANCHOR_DT)
        else {
            return false;
        };
        if step.throttle >= 1.0 || step.command.limited {
            return false;
        }
        c = Complex64::new(step.end[0], step.end[1]);
        v = step.velocity;
    }
    response_rows(c).is_some()
}

/// Replay an authored or forecast sequence of scale and turn rates through Physics.
/// A missing step ends the rollout. Callers can compare completed and limited
/// ticks across anchors and excursions using the same source sequence.
pub fn gesture_headroom(
    mut position: Complex64,
    mut velocity: [f64; 2],
    requested_rates: &[[f64; 2]],
    excursion: f64,
    max_speed: f64,
    dt: f64,
) -> Result<(usize, usize), String> {
    if !(0.0..=1.0).contains(&excursion) {
        return Err("gesture excursion must be between zero and one".into());
    }
    let mut limited_ticks = 0;
    for (tick, rates) in requested_rates.iter().enumerate() {
        let requested = rates.map(|rate| rate * excursion);
        let Some(step) = integrate_effect_command(
            position,
            velocity,
            solve(response_rows(position), requested, max_speed),
            dt,
        )? else {
            return Ok((tick, limited_ticks));
        };
        limited_ticks +=
            usize::from(step.geometry_limited || step.command.limited || step.throttle >= 1.0);
        position = Complex64::new(step.end[0], step.end[1]);
        velocity = step.velocity;
    }
    Ok((requested_rates.len(), limited_ticks))
}

/// Count unfinished or limited ticks for equally long shape forecasts.
fn shape_headroom_counts(
    position: Complex64,
    velocity: [f64; 2],
    forecasts: &[&[[f64; 2]]],
    excursion: f64,
    dt: f64,
) -> Result<Vec<usize>, String> {
    let ticks = forecasts.first().map_or(0, |rates| rates.len());
    if ticks == 0 || forecasts.iter().any(|rates| rates.len() != ticks) {
        return Err("shape previews require equal nonempty forecasts".into());
    }
    forecasts.iter().map(|rates| {
        let (completed, limited) =
            gesture_headroom(position, velocity, rates, excursion, 0.15, dt)?;
        Ok(ticks - completed + limited)
    }).collect()
}

/// The current shape is first, so equal counts preserve it.
pub fn shape_headroom_choice(
    position: Complex64,
    velocity: [f64; 2],
    forecasts: &[&[[f64; 2]]],
    excursion: f64,
    dt: f64,
) -> Result<(usize, Vec<usize>), String> {
    let counts = shape_headroom_counts(position, velocity, forecasts, excursion, dt)?;
    let (index, _) = counts.iter().enumerate().min_by_key(|(_, count)| *count)
        .ok_or_else(|| "shape previews require a current forecast".to_string())?;
    Ok((index, counts))
}

pub const SHAPE_HEADROOM_TARGETS: [[f64; 4]; 5] = {
    let quarter_turn = std::f64::consts::FRAC_PI_2;
    [
        [1.0, 0.0, 1.0, 0.0],
        [0.5, 0.0, 0.5, quarter_turn],
        [0.5, quarter_turn, 0.5, 0.0],
        [0.0, 0.0, 0.0, quarter_turn],
        [0.0, quarter_turn, 0.0, 0.0],
    ]
};

/// Estimate source separation from the forecast displacements relative to silence.
pub fn shape_trajectory_features(
    position: Complex64,
    velocity: [f64; 2],
    rates: &[[[f64; 2]; 3]],
    excursion: f64,
    dt: f64,
) -> Result<[f64; 5], String> {
    if rates.is_empty() || !(0.0..=1.0).contains(&excursion) {
        return Err("invalid shape trajectory forecast".into());
    }
    let mut states = [(position, velocity); 4];
    let (mut aa, mut bb, mut ab, mut zz, mut az, mut bz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let unresolved = [0.0, 0.0, 0.0, 0.0, 1.0];
    for &[first, second, combined] in rates {
        for ((position, velocity), rate) in states.iter_mut().zip([[0.0; 2], first, second, combined]) {
            let vector = rate.map(|value| value * excursion);
            let Some(step) = rotating_physics_step(
                *position, *velocity, [vector, [0.0; 2]], [1.0, 0.0], 0.15, dt,
            )? else {
                return Ok(unresolved);
            };
            *position = Complex64::new(step.end[0], step.end[1]);
            *velocity = step.velocity;
        }
        let [_, a, b, z] = states.map(|(position, _)| position - states[0].0);
        for (a, b, z) in [(a.re, b.re, z.re), (a.im, b.im, z.im)] {
            aa += a * a;
            bb += b * b;
            ab += a * b;
            zz += z * z;
            az += a * z;
            bz += b * z;
        }
    }
    let determinant = aa * bb - ab * ab;
    if determinant <= 0.0 || zz <= 0.0 {
        return Ok(unresolved);
    }
    let features = [
        (az - ab * bz / bb) / ((determinant / bb) * zz).sqrt(),
        (bz - ab * az / aa) / ((determinant / aa) * zz).sqrt(),
        ab / (aa * bb).sqrt(),
        (aa / bb).ln(),
        0.0,
    ];
    Ok(if features.iter().all(|value| value.is_finite()) { features } else { unresolved })
}

/// Compare hold and a 12.5% reduction of either source.
pub fn gain_balance_choice(
    position: Complex64,
    velocity: [f64; 2],
    solo_rates: &[[[f64; 2]; 2]],
    excursion: f64,
    dt: f64,
) -> Result<(usize, [Option<f64>; 3]), String> {
    let mut scores = [None; 3];
    let mut best = 0;
    let mut best_score = f64::NEG_INFINITY;
    for (action, gains) in [[1.0, 1.0], [0.875, 1.0], [1.0, 0.875]].into_iter().enumerate() {
        let rates: Vec<_> = solo_rates.iter().map(|[first, second]| {
            let a = first.map(|rate| rate * gains[0]);
            let b = second.map(|rate| rate * gains[1]);
            [a, b, [a[0] + b[0], a[1] + b[1]]]
        }).collect();
        let features = shape_trajectory_features(position, velocity, &rates, excursion, dt)?;
        if features[4] == 0.0 {
            let score = features[0].min(features[1]);
            scores[action] = Some(score);
            if score > best_score {
                best = action;
                best_score = score;
            }
        }
    }
    Ok((best, scores))
}

/// During the hold, interrupt only for a substantial gain in headroom.
pub fn shape_retarget_due(current_limits: usize, candidate_limits: usize, elapsed_ticks: usize) -> bool {
    let improvement = current_limits.saturating_sub(candidate_limits);
    improvement > 0 && (elapsed_ticks >= 32 || improvement >= 8)
}

/// Pick the widest supported excursion in a two-second sustained-input stress
/// test. Gain recovery is intentionally conservative at a routing transition.
pub fn rotating_transition_excursion(
    position: Complex64,
    velocity: [f64; 2],
    vectors: [[f64; 2]; 2],
    ceiling: f64,
    dt: f64,
) -> Result<Option<f64>, String> {
    if !(0.0..=1.0).contains(&ceiling) || !dt.is_finite() || dt <= 0.0 {
        return Err("invalid rotating transition probe".into());
    }
    let Some(command) = rotating_command(None, vectors, [1.0; 2], 0.15) else {
        return Ok(None);
    };
    const MAX_TICKS: usize = 128;
    let ticks = (2.0 / dt).ceil().clamp(1.0, MAX_TICKS as f64) as usize;
    let rates = [command.requested; MAX_TICKS];
    for divisor in [1.0, 2.0, 4.0, 8.0, 16.0] {
        let excursion = ceiling / divisor;
        if gesture_headroom(position, velocity, &rates[..ticks], excursion, 0.15, dt)?
            == (ticks, 0)
        {
            return Ok(Some(excursion));
        }
    }
    Ok(None)
}

/// Five timing candidates per tick, in hold, lead, lag, first Kepler,
/// second Kepler order. Each observation uses only already-seen commands.
pub fn articulation_rank_observations(
    position: Complex64,
    velocity: [f64; 2],
    history: &[[[f64; 2]; 5]],
    onset: &[f64],
    excursion: f64,
    dt: f64,
) -> Result<[[f32; 13]; 5], String> {
    if history.is_empty() || history.len() > 16 || onset.len() != history.len()
        || onset.iter().any(|value| !value.is_finite())
    {
        return Err("expected up to sixteen aligned articulation samples".into());
    }
    let mut observations = [[0.0; 13]; 5];
    for (candidate, observation) in observations.iter_mut().enumerate() {
        let mut rates = [[0.0; 2]; 30];
        let last = history[history.len() - 1][candidate];
        for (window, horizon) in [8, 16, 30].into_iter().enumerate() {
            for repeated in [false, true] {
                for (tick, rate) in rates[..horizon].iter_mut().enumerate() {
                    *rate = if repeated { history[tick % history.len()][candidate] } else { last };
                }
                let (done, limited) = gesture_headroom(
                    position, velocity, &rates[..horizon], excursion, 0.15, dt,
                )?;
                observation[2 * window + usize::from(repeated)] = (horizon - done + limited) as f32;
            }
        }
        observation[6] = onset.windows(2).enumerate().map(|(i, values)| {
            let [scale, turn] = history[i + 1][candidate];
            (values[1] - values[0]).max(0.0) * scale.hypot(turn)
        }).sum::<f64>() as f32;
        if candidate > 0 {
            observation[8 + candidate] = 1.0;
        }
    }
    let [baseline_limits, baseline_onset] = [observations[0][5], observations[0][6]];
    for observation in &mut observations {
        observation[7] = baseline_onset;
        observation[8] = baseline_limits;
    }
    Ok(observations)
}

/// Count directions in which a sustained effect command reaches a Physics
/// limit. The magnitude should come from causal command history.
pub fn directional_gesture_limits(
    position: Complex64,
    velocity: [f64; 2],
    magnitude: f64,
    excursion: f64,
    ticks: usize,
    dt: f64,
) -> Result<usize, String> {
    const MAX_TICKS: usize = 128;
    if !magnitude.is_finite() || magnitude < 0.0 || !(1..=MAX_TICKS).contains(&ticks)
        || !dt.is_finite() || dt <= 0.0
    {
        return Err("invalid directional gesture preview".into());
    }
    let mut limited = 0;
    for direction in 0..8 {
        let angle = direction as f64 * std::f64::consts::FRAC_PI_4;
        let (sin, cos) = angle.sin_cos();
        let rates = [[magnitude * cos, magnitude * sin]; MAX_TICKS];
        let result = gesture_headroom(position, velocity, &rates[..ticks], excursion, 0.15, dt)?;
        limited += usize::from(result != (ticks, 0));
    }
    Ok(limited)
}

pub fn anchor_headroom(origin: Complex64, effect: usize) -> f64 {
    let Some(&(direction, offset)) = [
        ([1.0, 0.0], 0.0),
        ([0.0, 1.0], 0.0),
        ([1.0, 1.0], 0.0),
        ([1.0, 1.0], std::f64::consts::FRAC_PI_2),
    ]
    .get(effect) else {
        return 0.0;
    };
    if response_rows(origin).is_none() {
        return 0.0;
    }
    ANCHOR_EFFECT_RATES
        .iter()
        .copied()
        .take_while(|&rate| probe_anchor(origin, direction, offset, rate))
        .last()
        .unwrap_or(0.0)
}

/// Presentation error expressed in the canonical per-hop control units.
pub fn presentation_error(current: [f64; 3], target: [f64; 3]) -> Option<[f64; 3]> {
    presentation_error_with_fine_turn(current, target, false)
}

pub fn presentation_error_with_fine_turn(
    current: [f64; 3],
    target: [f64; 3],
    fine_turn: bool,
) -> Option<[f64; 3]> {
    use crate::controls::{
        JULIA_ZOOM_MAX, JULIA_ZOOM_MIN, MAX_HUE_DELTA, MAX_ROTATION_DELTA, MAX_ZOOM_DELTA,
    };
    let [zoom, rotation, hue] = current;
    let [target_zoom, target_rotation, target_hue] = target;
    if !(JULIA_ZOOM_MIN..=JULIA_ZOOM_MAX).contains(&zoom)
        || !(JULIA_ZOOM_MIN..=JULIA_ZOOM_MAX).contains(&target_zoom)
        || current.iter().chain(&target).any(|x| !x.is_finite())
    {
        return None;
    }
    let shortest = |difference: f64, period: f64| {
        (difference + period / 2.0).rem_euclid(period) - period / 2.0
    };
    let errors = [
        (target_zoom / zoom).ln() / MAX_ZOOM_DELTA,
        shortest(target_rotation - rotation, std::f64::consts::TAU) / MAX_ROTATION_DELTA,
        shortest(target_hue - hue, 1.0) / MAX_HUE_DELTA,
    ];
    Some(std::array::from_fn(|axis| {
        let deadband = if axis == 1 && fine_turn {
            CAMERA_TURN_TRACKING_TOLERANCE / MAX_ROTATION_DELTA
        } else {
            0.02
        };
        if errors[axis].abs() < deadband {
            0.0
        } else {
            errors[axis]
        }
    }))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GestureInterpretation {
    pub rotating_mix: f64,
    pub offsets: [f64; 2],
}

impl GestureInterpretation {
    fn valid(self) -> bool {
        (0.0..=1.0).contains(&self.rotating_mix)
            && self.offsets.iter().all(|angle| angle.is_finite())
    }
}

/// Move between held interpretations on the audio clock without rebinding.
pub struct GestureTransition {
    start: GestureInterpretation,
    target: GestureInterpretation,
    elapsed: f64,
    duration: f64,
}

impl GestureTransition {
    pub fn new(initial: GestureInterpretation, duration: f64) -> Option<Self> {
        if !initial.valid() || !duration.is_finite() || duration <= 0.0 {
            return None;
        }
        Some(Self {
            start: initial,
            target: initial,
            elapsed: duration,
            duration,
        })
    }

    pub fn retarget(&mut self, target: GestureInterpretation) -> bool {
        if !target.valid() {
            return false;
        }
        if self.target != target {
            self.start = self.current();
            self.target = target;
            self.elapsed = 0.0;
        }
        true
    }

    pub fn advance(&mut self, dt: f64) -> Option<GestureInterpretation> {
        if !dt.is_finite() || dt < 0.0 {
            return None;
        }
        self.elapsed = (self.elapsed + dt).min(self.duration);
        Some(self.current())
    }

    fn current(&self) -> GestureInterpretation {
        if self.elapsed >= self.duration {
            return self.target;
        }
        let unit = self.elapsed / self.duration;
        let blend = unit * unit * (3.0 - 2.0 * unit);
        GestureInterpretation {
            rotating_mix: self.start.rotating_mix
                + blend * (self.target.rotating_mix - self.start.rotating_mix),
            offsets: std::array::from_fn(|i| {
                let difference = self.target.offsets[i] - self.start.offsets[i];
                self.start.offsets[i] + blend * difference.sin().atan2(difference.cos())
            }),
        }
    }
}

/// Blend two routings before the single speed budget is applied.
pub fn blended_physics_step(
    c: Complex64,
    velocity: [f64; 2],
    distinct: [f64; 2],
    vectors: [[f64; 2]; 2],
    gains: [f64; 2],
    mix: f64,
    max_speed: f64,
    dt: f64,
) -> Result<Option<PhysicsStep>, String> {
    if !(0.0..=1.0).contains(&mix) {
        return Ok(None);
    }
    let (Some(separate), Some(rotating)) = (
        command(None, distinct, gains, max_speed),
        rotating_command(None, vectors, gains, max_speed),
    ) else {
        return Ok(None);
    };
    let requested = std::array::from_fn(|axis| {
        (1.0 - mix) * separate.requested[axis] + mix * rotating.requested[axis]
    });
    integrate_effect_command(
        c,
        velocity,
        solve(response_rows(c), requested, max_speed),
        dt,
    )
}

/// Invert the classical flat area clock by bracketing its strictly increasing
/// mean anomaly. The scope is the ellipse in effect-rate space.
pub fn kepler_eccentric_anomaly(mean_phase: f64, eccentricity: f64) -> Option<f64> {
    if !mean_phase.is_finite() || !(0.0..1.0).contains(&eccentricity) {
        return None;
    }
    let mean = mean_phase.rem_euclid(std::f64::consts::TAU);
    if eccentricity == 0.0 {
        return Some(mean);
    }
    let mut low = mean - eccentricity;
    let mut high = mean + eccentricity;
    for _ in 0..48 {
        let estimate = (low + high) * 0.5;
        if estimate - eccentricity * estimate.sin() < mean {
            low = estimate;
        } else {
            high = estimate;
        }
    }
    Some((low + high) * 0.5)
}

/// A flat Kepler ellipse, recentered to have zero mean requested rate per cycle.
/// Recentring translates the focus too, so equal swept areas are preserved.
pub fn kepler_display_vector(
    phase: Option<f64>,
    offset: f64,
    eccentricity: f64,
) -> Option<[f64; 2]> {
    if !offset.is_finite() || !(0.0..1.0).contains(&eccentricity) {
        return None;
    }
    let Some(phase) = phase else {
        return Some([0.0; 2]);
    };
    if eccentricity == 0.0 {
        return Some(display_phase_vector(Some(phase), offset));
    }
    let anomaly = kepler_eccentric_anomaly(phase + offset, eccentricity)?;
    let (sin, cos) = anomaly.sin_cos();
    let base = 0.00075 / (1.0 + 0.5 * eccentricity);
    Some([
        base * (cos + 0.5 * eccentricity),
        base * (1.0 - eccentricity * eccentricity).sqrt() * sin,
    ])
}

/// Interpolate the two source shapes on the same clock as gesture routing.
pub struct SourceShapeTransition([GestureTransition; 2]);

#[test]
fn source_shape_retargets_continuously_across_angle_wrap() {
    let mut transition = SourceShapeTransition::new([[1.0, 3.0], [0.5, 0.0]], 1.0).unwrap();
    assert!(transition.retarget([[0.0, -3.0], [0.0, 1.0]]));
    let middle = transition.advance(0.5).unwrap();
    assert!((middle[0][1] - std::f64::consts::PI).abs() < 1e-12);
    assert!(!transition.retarget([[0.0, 0.0], [2.0, 0.0]]));
    assert_eq!(transition.advance(0.0), Some(middle));
    let target = [[0.75, 2.8], [1.0, 0.0]];
    assert!(transition.retarget(target));
    assert_eq!(transition.advance(0.0), Some(middle));
    assert_eq!(transition.advance(1.0), Some(target));
}

impl SourceShapeTransition {
    pub fn new(shapes: [[f64; 2]; 2], duration: f64) -> Option<Self> {
        let [a, b] = shapes.map(Self::interpretation);
        Some(Self([
            GestureTransition::new(a, duration)?,
            GestureTransition::new(b, duration)?,
        ]))
    }

    pub fn retarget(&mut self, shapes: [[f64; 2]; 2]) -> bool {
        let [a, b] = shapes.map(Self::interpretation);
        a.valid() && b.valid() && self.0[0].retarget(a) && self.0[1].retarget(b)
    }

    pub fn advance(&mut self, dt: f64) -> Option<[[f64; 2]; 2]> {
        let a = self.0[0].advance(dt)?;
        let b = self.0[1].advance(dt)?;
        Some([a, b].map(|shape| [shape.rotating_mix, shape.offsets[0]]))
    }

    fn interpretation([aspect, orientation]: [f64; 2]) -> GestureInterpretation {
        GestureInterpretation {
            rotating_mix: aspect,
            offsets: [orientation, 0.0],
        }
    }
}

/// Apply one source's oriented ellipse in scale/turn coordinates.
/// Flattening is the minor-to-major ratio, with zero producing a line.
pub fn shape_display_vector(
    vector: [f64; 2],
    flattening: f64,
    orientation: f64,
) -> Option<[f64; 2]> {
    if !(0.0..=1.0).contains(&flattening)
        || !orientation.is_finite()
        || vector.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let [x, y] = vector;
    let y = y * flattening;
    let (sin, cos) = orientation.sin_cos();
    Some([cos * x - sin * y, sin * x + cos * y])
}

/// Causal excursion feedback. Input is the previous executed throttle.
pub struct ExcursionFeedback {
    fraction: f64,
}

impl Default for ExcursionFeedback {
    fn default() -> Self {
        Self { fraction: 1.0 }
    }
}

impl ExcursionFeedback {
    pub fn fraction(&self) -> f64 {
        self.fraction
    }

    pub fn observe(&mut self, throttle: f64, motion_limited: bool, dt: f64) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if motion_limited || throttle >= 0.999999 {
            self.fraction *= (-12.0 * dt).exp();
        } else if (0.0..0.7).contains(&throttle) {
            self.fraction += (1.0 - self.fraction) * -(-0.8 * dt).exp_m1();
        }
    }
}

/// Span of the phase-only term in normalized squared excursion.
pub fn interference_span(phase_pairs: &[[f64; 2]], gains: [f64; 2]) -> Option<f64> {
    if !valid_gains(gains)
        || phase_pairs.len() < 2
        || phase_pairs.iter().flatten().any(|p| !p.is_finite())
    {
        return None;
    }
    let sum = gains[0] + gains[1];
    if sum == 0.0 {
        return Some(0.0);
    }
    let (minimum, maximum) = phase_pairs
        .iter()
        .map(|[a, b]| {
            (a.rem_euclid(std::f64::consts::TAU) - b.rem_euclid(std::f64::consts::TAU)).cos()
        })
        .fold((1.0_f64, -1.0_f64), |(low, high), value| {
            (low.min(value), high.max(value))
        });
    // Normalizing each gain before multiplication preserves very small balances.
    Some(2.0 * (gains[0] / sum) * (gains[1] / sum) * (maximum - minimum))
}

#[cfg(test)]
mod interference_tests {
    use super::interference_span;
    use std::f64::consts::PI;

    #[test]
    fn swing_requires_relative_motion_and_nonzero_gains() {
        let phases = [[0.0, 0.0], [PI, 0.0]];
        assert_eq!(interference_span(&phases, [1.0, 1.0]), Some(1.0));
        assert_eq!(interference_span(&phases, [1.0, 0.0]), Some(0.0));
        assert_eq!(
            interference_span(&[[0.0, 0.0], [PI, PI]], [1.0, 1.0]),
            Some(0.0)
        );
        assert!(interference_span(&phases, [1.0, 0.01]).unwrap() < 0.04);
    }
}

/// Fraction of a complete gain window with two supported roles.
pub fn pair_support(present: &[u8]) -> Option<f32> {
    if present.len() != GAIN_WINDOW_TICKS || present.iter().any(|flag| *flag > 1) {
        return None;
    }
    let count: u32 = present.iter().copied().map(u32::from).sum();
    Some(count as f32 / GAIN_WINDOW_TICKS as f32)
}

pub const REPRISE_WINDOW_TICKS: usize = 48;
type AudioFrame = [f64; crate::features::BASE_FEATURES_PER_FRAME];

type RepriseSpectrum = [f64; 13];

/// Compare pitch-class agreement and onset agreement within two hops of alignment.
pub fn reprise_spectral_similarity(
    reference: &[RepriseSpectrum],
    current: &[RepriseSpectrum],
) -> Option<[f32; 2]> {
    reprise_spectral_match(reference, current).map(|(similarity, _)| similarity)
}

fn reprise_spectral_match(
    reference: &[RepriseSpectrum],
    current: &[RepriseSpectrum],
) -> Option<([f32; 2], i32)> {
    if reference.len() != REPRISE_WINDOW_TICKS
        || current.len() != REPRISE_WINDOW_TICKS
        || reference
            .iter()
            .chain(current)
            .flatten()
            .any(|value| !value.is_finite())
    {
        return None;
    }
    let pitch = reference
        .iter()
        .zip(current)
        .map(|(a, b)| {
            a[..12]
                .iter()
                .zip(&b[..12])
                .map(|(x, y)| x * y)
                .sum::<f64>()
        })
        .sum::<f64>()
        / REPRISE_WINDOW_TICKS as f64;
    let (onset, lag) = [0_i32, -1, 1, -2, 2]
        .into_iter()
        .map(|lag| {
            let a = &reference[(-lag).max(0) as usize..];
            let b = &current[lag.max(0) as usize..];
            let count = a.len().min(b.len());
            let a_mean = a[..count].iter().map(|frame| frame[12]).sum::<f64>() / count as f64;
            let b_mean = b[..count].iter().map(|frame| frame[12]).sum::<f64>() / count as f64;
            let (cov, aa, bb) = a
                .iter()
                .zip(b)
                .fold((0.0, 0.0, 0.0), |(cov, aa, bb), (a, b)| {
                    let x = a[12] - a_mean;
                    let y = b[12] - b_mean;
                    (cov + x * y, aa + x * x, bb + y * y)
                });
            (cov / (aa * bb).sqrt().max(1e-8), lag)
        })
        .fold((-f64::INFINITY, 0), |best, candidate| {
            if candidate.0 > best.0 {
                candidate
            } else {
                best
            }
        });
    Some(([pitch as f32, onset as f32], lag))
}

/// A fixed causal reference and a sliding window of the newest audio frames.
#[derive(Default)]
pub struct RepriseMemory {
    recent: std::collections::VecDeque<AudioFrame>,
    reference: Option<Vec<AudioFrame>>,
    spectral_recent: std::collections::VecDeque<RepriseSpectrum>,
    spectral_reference: Option<Vec<RepriseSpectrum>>,
    matched_until: Option<f64>,
    matched_log_level: Option<f64>,
    matched_log_centroid: Option<f64>,
    recent_onset_lag: Option<i32>,
    matched_onset_lag: Option<i32>,
    last_match_time: Option<f64>,
    nearby_matches: u8,
}

impl RepriseMemory {
    /// Keep a detected return pending briefly while its source pair recovers.
    pub fn recall_ready(&mut self, time: f64, matched: bool, pair_present: bool) -> bool {
        self.recall_ready_with_policy(time, matched, pair_present, false)
    }

    /// A spectral match without a usable pair needs corroboration to remain pending.
    pub fn recall_ready_spectral(&mut self, time: f64, matched: bool, pair_present: bool) -> bool {
        self.recall_ready_with_policy(time, matched, pair_present, true)
    }

    fn recall_ready_with_policy(
        &mut self,
        time: f64,
        matched: bool,
        pair_present: bool,
        corroborate_pending: bool,
    ) -> bool {
        const MATCH_HOLD_SECONDS: f64 = 1.5;
        if !time.is_finite() {
            return false;
        }
        if matched {
            self.nearby_matches = if self
                .last_match_time
                .is_some_and(|last| (0.0..=0.25).contains(&(time - last)))
            {
                self.nearby_matches.saturating_add(1)
            } else {
                1
            };
            self.last_match_time = Some(time);
            if corroborate_pending && !pair_present && self.nearby_matches < 3 {
                return false;
            }
            self.matched_onset_lag = self.recent_onset_lag;
            let hold = if self.nearby_matches >= 3 {
                2.5
            } else {
                MATCH_HOLD_SECONDS
            };
            let until = time + hold;
            self.matched_until = Some(
                self.matched_until
                    .map_or(until, |previous| previous.max(until)),
            );
            if let Some(reference) = &self.reference {
                let log_ratio = |feature: crate::features::BaseFeature| {
                    let index = feature.index();
                    let original = reference.iter().map(|frame| frame[index]).sum::<f64>();
                    let returning = self.recent.iter().map(|frame| frame[index]).sum::<f64>();
                    (original > 1e-8 && returning > 1e-8).then(|| (returning / original).ln())
                };
                self.matched_log_level = log_ratio(crate::features::BaseFeature::RmsEnergy);
                self.matched_log_centroid = log_ratio(crate::features::BaseFeature::Centroid);
            }
        }
        if self.matched_until.is_some_and(|until| time > until) {
            self.matched_until = None;
            self.matched_log_level = None;
            self.matched_log_centroid = None;
            self.matched_onset_lag = None;
        }
        let ready = pair_present && self.matched_until.take().is_some();
        if ready {
            self.last_match_time = None;
            self.nearby_matches = 0;
        }
        ready
    }

    pub fn has_reference(&self) -> bool {
        self.reference.is_some()
    }

    pub fn matched_log_level(&self) -> Option<f64> {
        self.matched_log_level
    }
    pub fn matched_log_centroid(&self) -> Option<f64> {
        self.matched_log_centroid
    }

    /// Positive lag means the returning onsets align two or fewer hops later.
    pub fn matched_onset_lag(&self) -> Option<i32> {
        self.matched_onset_lag
    }

    pub fn observe_spectral(
        &mut self,
        features: &[f64],
        chroma: &[f64],
        remember: bool,
    ) -> Option<[f32; 2]> {
        self.recent_onset_lag = None;
        let chroma: &[f64; 12] = chroma.try_into().ok()?;
        let (frames, tail) = features.as_chunks::<{ crate::features::BASE_FEATURES_PER_FRAME }>();
        let newest = frames.last()?;
        if !tail.is_empty() || newest.iter().chain(chroma).any(|value| !value.is_finite()) {
            return None;
        }
        let mut spectrum = [0.0; 13];
        spectrum[..12].copy_from_slice(chroma);
        spectrum[12] = newest[crate::features::BaseFeature::OnsetEnvelope.index()];
        if self.spectral_recent.len() == REPRISE_WINDOW_TICKS {
            self.spectral_recent.pop_front();
        }
        self.spectral_recent.push_back(spectrum);
        let has_match_input = self.observe(features, remember).is_some();
        if self.reference.is_some()
            && self.spectral_reference.is_none()
            && self.spectral_recent.len() == REPRISE_WINDOW_TICKS
        {
            self.spectral_reference = Some(self.spectral_recent.iter().copied().collect());
        }
        if !has_match_input {
            return None;
        }
        let (similarity, lag) = reprise_spectral_match(
            self.spectral_reference.as_deref()?,
            self.spectral_recent.make_contiguous(),
        )?;
        self.recent_onset_lag = Some(lag);
        Some(similarity)
    }

    pub fn observe(&mut self, features: &[f64], remember: bool) -> Option<AudioFrame> {
        let (frames, tail) = features.as_chunks::<{ crate::features::BASE_FEATURES_PER_FRAME }>();
        if !tail.is_empty() || frames.last()?.iter().any(|value| !value.is_finite()) {
            return None;
        }
        if self.recent.len() == REPRISE_WINDOW_TICKS {
            self.recent.pop_front();
        }
        self.recent.push_back(*frames.last()?);
        if self.recent.len() < REPRISE_WINDOW_TICKS {
            return None;
        }
        if remember && self.reference.is_none() {
            self.reference = Some(self.recent.iter().copied().collect());
            return None;
        }
        let reference = self.reference.as_ref()?;
        Some(std::array::from_fn(|axis| {
            let size = REPRISE_WINDOW_TICKS as f64;
            let a_mean = reference.iter().map(|frame| frame[axis]).sum::<f64>() / size;
            let b_mean = self.recent.iter().map(|frame| frame[axis]).sum::<f64>() / size;
            let (cov, aa, bb) = reference.iter().zip(&self.recent).fold(
                (0.0, 0.0, 0.0),
                |(cov, aa, bb), (a, b)| {
                    let x = a[axis] - a_mean;
                    let y = b[axis] - b_mean;
                    (cov + x * y, aa + x * x, bb + y * y)
                },
            );
            cov / (aa * bb).sqrt().max(1e-8)
        }))
    }
}

#[cfg(test)]
mod reprise_spectral_tests {
    use super::*;

    #[test]
    fn spectral_reprise_waits_for_corroboration_during_dropout() {
        let mut memory = RepriseMemory::default();
        assert!(!memory.recall_ready_spectral(1.0, true, false));
        assert!(!memory.recall_ready_spectral(1.02, true, false));
        assert!(!memory.recall_ready_spectral(1.15, false, true));
        assert!(memory.recall_ready_spectral(2.0, true, true));
        for time in [3.0, 3.02, 3.04] {
            assert!(!memory.recall_ready_spectral(time, true, false));
        }
        assert!(memory.recall_ready_spectral(3.2, false, true));
    }

    #[test]
    fn spectral_similarity_tolerates_a_small_onset_shift() {
        let mut reference = [[0.0; 13]; REPRISE_WINDOW_TICKS];
        let mut shifted = reference;
        for frame in reference.iter_mut().chain(&mut shifted) {
            frame[9] = 1.0;
        }
        reference[7][12] = 1.0;
        shifted[9][12] = 1.0;
        assert_eq!(
            reprise_spectral_similarity(&reference, &shifted),
            Some([1.0, 1.0])
        );
        assert_eq!(
            reprise_spectral_match(&reference, &shifted),
            Some(([1.0, 1.0], 2))
        );
        assert_eq!(
            reprise_spectral_match(&shifted, &reference),
            Some(([1.0, 1.0], -2))
        );
        for frame in &mut shifted {
            frame[9] = 0.0;
            frame[4] = 1.0;
        }
        assert_eq!(
            reprise_spectral_similarity(&reference, &shifted),
            Some([0.0, 1.0])
        );
    }
}

/// Mean image difference over RGB channels in equal-sized RGBA samples.
pub fn camera_rgb_change(reference: &[u8], candidate: &[u8]) -> Option<f64> {
    if reference.is_empty() || reference.len() != candidate.len() || reference.len() % 4 != 0 {
        return None;
    }
    let difference: u64 = reference
        .chunks_exact(4)
        .zip(candidate.chunks_exact(4))
        .flat_map(|(a, b)| a[..3].iter().zip(&b[..3]))
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    Some(difference as f64 / (reference.len() / 4 * 3) as f64)
}

const CAMERA_TURN_TRACKING_TOLERANCE: f64 = 0.00008;

pub fn camera_turn_verification_angle(angle: f64) -> f64 {
    (angle.abs() - CAMERA_TURN_TRACKING_TOLERANCE)
        .max(0.0)
        .copysign(angle)
}

pub const CAMERA_TURN_ANGLES: [f32; 5] = [0.001, 0.0025, 0.005, 0.01, 0.02];

/// Candidates in preview order, with a stable hold when improvement is negligible.
pub fn camera_alignment_turn(errors: &[f32]) -> Option<f64> {
    let baseline = f64::from(*errors.first()?);
    if errors.len() != 1 + 2 * CAMERA_TURN_ANGLES.len()
        || errors
            .iter()
            .any(|error| !error.is_finite() || *error < 0.0)
    {
        return None;
    }
    let (index, error) = errors
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))?;
    if index == 0 || baseline - f64::from(*error) < 0.25 {
        return Some(0.0);
    }
    let angle = CAMERA_TURN_ANGLES[(index - 1) % CAMERA_TURN_ANGLES.len()];
    Some(
        f64::from(angle)
            * if index <= CAMERA_TURN_ANGLES.len() {
                1.0
            } else {
                -1.0
            },
    )
}

/// Pick the smallest candidate that reaches the requested image difference.
pub fn camera_turn_angle(changes: &[f32], requested: f64) -> Option<f64> {
    if changes.len() != CAMERA_TURN_ANGLES.len()
        || !requested.is_finite()
        || changes
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return None;
    }
    if requested == 0.0 {
        return Some(0.0);
    }
    Some(
        changes
            .iter()
            .zip(CAMERA_TURN_ANGLES)
            .find(|(change, _)| f64::from(**change) >= requested.abs())
            .map_or(0.0, |(_, angle)| f64::from(angle).copysign(requested)),
    )
}

/// Mean magnitude of the angular image derivative in a square RGBA preview.
/// Units are 8-bit RGB levels per radian. Alpha does not enter the score.
pub fn camera_turn_sensitivity(rgba: &[u8], side: usize) -> Option<f64> {
    if side < 3 || rgba.len() != side.checked_mul(side)?.checked_mul(4)? {
        return None;
    }
    let center = (side - 1) as f64 * 0.5;
    let row_stride = 4 * side;
    let mut total = 0.0;
    for row in 1..side - 1 {
        let y = row as f64 - center;
        for column in 1..side - 1 {
            let x = column as f64 - center;
            let pixel = 4 * (row * side + column);
            for channel in pixel..pixel + 3 {
                let dx = f64::from(rgba[channel + 4]) - f64::from(rgba[channel - 4]);
                let dy =
                    f64::from(rgba[channel + row_stride]) - f64::from(rgba[channel - row_stride]);
                total += (x * dy - y * dx).abs();
            }
        }
    }
    Some(total / (6.0 * ((side - 2) * (side - 2)) as f64))
}

#[cfg(test)]
mod camera_turn_tests {
    use super::{
        camera_rgb_change, camera_turn_angle, camera_turn_sensitivity, presentation_error,
        presentation_error_with_fine_turn,
    };

    #[test]
    fn camera_alignment_prefers_hold_over_noise() {
        let mut errors = [4.0; 11];
        errors[2] = 3.9;
        assert_eq!(super::camera_alignment_turn(&errors), Some(0.0));
        errors[7] = 2.5;
        assert_eq!(
            super::camera_alignment_turn(&errors),
            Some(-f64::from(0.0025_f32))
        );
    }

    #[test]
    fn rgb_change_ignores_alpha_and_rejects_shape_mismatch() {
        assert_eq!(camera_rgb_change(&[0, 5, 7, 0], &[3, 2, 7, 255]), Some(2.0));
        assert_eq!(camera_rgb_change(&[0; 4], &[0; 8]), None);
    }

    #[test]
    fn camera_lesson_can_hold_or_request_a_small_signed_turn() {
        let changes = [1.0, 4.0, 6.0, 7.0, 9.0];
        assert_eq!(camera_turn_angle(&changes, 10.0), Some(0.0));
        assert_eq!(
            camera_turn_angle(&changes, -3.0),
            Some(-f64::from(0.0025_f32))
        );
        let current = [1.0, 0.0, 0.0];
        let target = [1.0, 0.001, 0.0];
        assert_eq!(presentation_error(current, target), Some([0.0; 3]));
        assert!(presentation_error_with_fine_turn(current, target, true).unwrap()[1] > 0.0);
    }

    #[test]
    fn angular_derivative_distinguishes_radial_and_directional_patterns() {
        let preview = |value: fn(i32, i32) -> u8| {
            (-2..=2)
                .flat_map(|y| (-2..=2).flat_map(move |x| [value(x, y); 4]))
                .collect::<Vec<_>>()
        };
        let radial = preview(|x, y| (x * x + y * y) as u8);
        let directional = preview(|x, _| (10 * (x + 2)) as u8);
        assert_eq!(camera_turn_sensitivity(&radial, 5), Some(0.0));
        assert_eq!(camera_turn_sensitivity(&directional, 5), Some(20.0 / 3.0));
        assert_eq!(camera_turn_sensitivity(&directional, 4), None);
    }
}
