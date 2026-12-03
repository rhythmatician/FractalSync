//! Experimental spectral-lock reference planning for #339.
//!
//! This is not a constraint solver or a Player controller. A caller chooses
//! an ordered CycleBank pair, checks its epoch/freshness, and requests a
//! from-rest reference path. Neither engagement nor release mutates Physics.
//! See docs/research/339-spectral-lock.md.

use crate::cycle_bank::{CycleMode, CycleRelation};
use crate::direct_steering::SteeringState;
use crate::manifold::{induced_metric, ManifoldConfig};
use crate::model_io::marked_repelling_multiplier;
use num_complex::Complex64;
use std::f64::consts::{PI, TAU};

const MARGIN: f64 = 1.0e-9;
const ROUNDTRIP_TOL: f64 = 1.0e-8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpectralTarget {
    numerator: u32,
    order: u32,
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl SpectralTarget {
    /// p/q means cycles of A per cycle of B. Reduce and take modulo one.
    /// Integer ratios are the excluded order-one cusp, not a proper family.
    pub fn from_ratio(p: u32, q: u32) -> Option<Self> {
        if p == 0 || q == 0 {
            return None;
        }
        let d = gcd(p, q);
        let order = q / d;
        if order == 1 {
            return None;
        }
        Some(Self {
            numerator: (p / d) % order,
            order,
        })
    }

    pub fn numerator(self) -> u32 {
        self.numerator
    }

    pub fn order(self) -> u32 {
        self.order
    }

    /// Canonical inverse turn on [0, 2π); proper orders exclude 0 and 2π.
    pub fn turn(self) -> f64 {
        TAU * f64::from(self.order - self.numerator) / f64::from(self.order)
    }

    pub fn position(self, scale: f64) -> Option<Complex64> {
        effect_position(scale, self.turn())
    }
}

/// Conservative research defaults, not learned thresholds or user settings.
/// A production caller must separately require sustained evidence and track
/// the stream epoch, relation age, and snapshot freshness. Mode IDs are local
/// to the epoch.
#[derive(Clone, Copy, Debug)]
pub struct EvidenceGate {
    pub min_confidence: f64,
    pub min_mode_age: u64,
    pub max_frequency_residual: f64,
    pub max_phase_variance: f64,
}

impl Default for EvidenceGate {
    fn default() -> Self {
        Self {
            min_confidence: 0.8,
            min_mode_age: 16,
            max_frequency_residual: 0.02,
            max_phase_variance: 0.10,
        }
    }
}

impl EvidenceGate {
    /// First and second are the intentionally ordered modes. The same stored
    /// relation can be read in either orientation. A mode's phase is NOT
    /// the multiplier angle; generalized phase is an alignment diagnostic.
    /// This stateless gate does not establish fresh or persistent evidence.
    pub fn target(
        self,
        relation: &CycleRelation,
        first: &CycleMode,
        second: &CycleMode,
    ) -> Option<SpectralTarget> {
        let valid_probability = |v: f64| (0.0..=1.0).contains(&v);
        if !valid_probability(self.min_confidence)
            || !valid_probability(self.max_frequency_residual)
            || !valid_probability(self.max_phase_variance)
            || !valid_probability(relation.phase_stability)
            || relation.phase_stability > self.max_phase_variance
            || !valid_probability(relation.freq_residual)
            || relation.freq_residual > self.max_frequency_residual
            || !relation.generalized_phase.is_finite()
            || first.id == second.id
            || relation.m == 0
            || relation.n == 0
        {
            return None;
        }
        for mode in [first, second] {
            if !mode.frequency_hz.is_finite()
                || mode.frequency_hz <= 0.0
                || !mode.phase.is_finite()
                || !valid_probability(mode.confidence)
                || mode.confidence < self.min_confidence
                || mode.missing_observations != 0
                || mode.age < self.min_mode_age
            {
                return None;
            }
        }
        // Stored convention: m*f_i ≈ n*f_j, not f_i/f_j = m/n.
        let (p, q, i, j) = if (relation.i_id, relation.j_id) == (first.id, second.id) {
            (relation.n, relation.m, first, second)
        } else if (relation.i_id, relation.j_id) == (second.id, first.id) {
            (relation.m, relation.n, second, first)
        } else {
            return None;
        };
        let lhs = f64::from(relation.m) * i.frequency_hz;
        let rhs = f64::from(relation.n) * j.frequency_hz;
        let residual = (lhs - rhs).abs() / rhs.abs().max(1.0e-12);
        if !residual.is_finite() || residual > self.max_frequency_residual {
            return None;
        }
        SpectralTarget::from_ratio(p, q)
    }
}

#[derive(Clone, Copy, Debug)]
struct EffectPoint {
    scale: f64,
    turn: f64,
}

fn valid_multiplier(m: Complex64) -> bool {
    m.norm().is_finite() && m.norm() > 1.0 + MARGIN && m.re < 1.0 - MARGIN
}

fn parameter(m: Complex64) -> Complex64 {
    m * (2.0 - m) / 4.0
}

/// Strict marked repelling chart with a numerical margin and Map disk guard.
/// This does not assert membership of any particular attracting component.
pub fn effect_position(scale: f64, turn: f64) -> Option<Complex64> {
    if !scale.is_finite() || !turn.is_finite() || scale >= 0.0 {
        return None;
    }
    let m = Complex64::from_polar((-scale).exp(), -turn);
    if !valid_multiplier(m) {
        return None;
    }
    let c = parameter(m);
    if !(c.norm() < 2.0 - MARGIN) {
        return None;
    }
    let roundtrip = marked_repelling_multiplier(c)?;
    ((roundtrip - m).norm() <= ROUNDTRIP_TOL).then_some(c)
}

fn coordinates(c: Complex64) -> Option<EffectPoint> {
    if !(c.norm() < 2.0 - MARGIN) {
        return None;
    }
    let m = marked_repelling_multiplier(c)?;
    if !valid_multiplier(m) {
        return None;
    }
    Some(EffectPoint {
        scale: -m.norm().ln(),
        turn: (-m.arg()).rem_euclid(TAU),
    })
}

/// One monotone motion along a coordinate line. Acquisitions move at fixed
/// scale; locked excursions move at fixed turn. Endpoints are at rest.
/// No shortest-arc wrap: for S<0 the marked chart is one open angular arc
/// around π, so wrapping across 0/2π would leave the sheet.
#[derive(Clone, Copy, Debug)]
pub struct SpectralPath {
    start: SteeringState,
    from: EffectPoint,
    to: EffectPoint,
    end: Complex64,
    duration: f64,
}

impl SpectralPath {
    /// Compare off (blend=0), partial angular bias (0<blend<1), and exact
    /// acquisition (blend=1). This is a finite path, not a soft force law.
    pub fn acquire(
        start: SteeringState,
        target: SpectralTarget,
        blend: f64,
        max_speed: f64,
        config: &ManifoldConfig,
    ) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&blend) {
            return Err("expected finite blend in [0,1]".into());
        }
        let from = coordinates(start.position).ok_or("invalid starting chart position")?;
        let to = EffectPoint {
            scale: from.scale,
            turn: from.turn + blend * (target.turn() - from.turn),
        };
        // Do not require the full target to be feasible for a partial bias:
        // only the actual interpolated endpoint and swept arc must be valid.
        Self::plan(start, from, to, max_speed, config)
    }

    /// Request a new scale from a settled point already on the selected
    /// contour. A different target needs an explicit acquisition first.
    pub fn locked_scale(
        start: SteeringState,
        target: SpectralTarget,
        scale: f64,
        max_speed: f64,
        config: &ManifoldConfig,
    ) -> Result<Self, String> {
        let from = coordinates(start.position).ok_or("invalid starting chart position")?;
        let turn = target.turn();
        if (from.turn - turn).abs() > ROUNDTRIP_TOL {
            return Err("acquire the target before requesting locked scale".into());
        }
        // Use the observed angle (within roundoff of target), so no snap
        // or tiny angular drift is introduced by the radial excursion.
        Self::scale_excursion(start, scale, max_speed, config)
    }

    /// Same radial gesture for the unlocked and partial-bias controls, so
    /// the comparison can differ only in the acquired turn coordinate.
    pub fn scale_excursion(
        start: SteeringState,
        scale: f64,
        max_speed: f64,
        config: &ManifoldConfig,
    ) -> Result<Self, String> {
        let from = coordinates(start.position).ok_or("invalid starting chart position")?;
        let to = EffectPoint { scale, turn: from.turn };
        Self::plan(start, from, to, max_speed, config)
    }

    fn plan(
        start: SteeringState,
        from: EffectPoint,
        to: EffectPoint,
        max_speed: f64,
        config: &ManifoldConfig,
    ) -> Result<Self, String> {
        if start.velocity != Complex64::default() {
            return Err("experimental acquisition requires rest; no momentum projection".into());
        }
        if !max_speed.is_finite() || max_speed <= 0.0 {
            return Err("expected positive finite intrinsic speed budget".into());
        }
        effect_position(from.scale, from.turn).ok_or("invalid reference start")?;
        let end = effect_position(to.scale, to.turn).ok_or("invalid reference endpoint")?;
        if from.scale == to.scale {
            // For fixed r, c has magnitude r/4 sqrt(4+r²-4r cos T).
            // Chart validity is worst at an endpoint, Map radius is worst
            // either at an endpoint or at π if the angular interval spans it.
            let lo = from.turn.min(to.turn);
            let hi = from.turn.max(to.turn);
            if lo <= PI && PI <= hi {
                effect_position(from.scale, PI).ok_or("acquisition crosses the Map wall")?;
            }
        } else if from.turn != to.turn {
            return Err("only a single coordinate may vary".into());
        }
        // On a fixed-turn radial segment both endpoint multipliers have
        // Re(m)<1 and |m|>1. These constraints persist. |c| increases
        // strictly with r on that domain, so its maximum is an endpoint.
        // These checks are analytic interval screens with f64 margins,
        // not machine-certified interval arithmetic.
        let mut path = Self { start, from, to, end, duration: 1.0 };
        let peak = path.sampled_peak_speed(1024, config)?;
        path.duration = (peak / (0.75 * max_speed)).max(0.04);
        if !path.duration.is_finite() {
            return Err("nonfinite duration".into());
        }
        let checked = path.sampled_peak_speed(4093, config)?;
        path.duration *= (checked / (0.75 * max_speed)).max(1.0);
        if !path.duration.is_finite() || path.sampled_peak_speed(4096, config)? > max_speed {
            return Err("could not screen the intrinsic speed budget".into());
        }
        Ok(path)
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Analytic position and velocity. The caller may stop consuming this
    /// reference at any time; release must carry the sampled state forward.
    pub fn sample(&self, elapsed: f64) -> Result<SteeringState, String> {
        if !elapsed.is_finite() {
            return Err("nonfinite elapsed time".into());
        }
        if elapsed <= 0.0 {
            return Ok(self.start);
        }
        if elapsed >= self.duration {
            return Ok(SteeringState {
                position: self.end,
                velocity: Complex64::default(),
            });
        }
        let u = elapsed / self.duration;
        let smooth = u.powi(3) * (10.0 + u * (-15.0 + 6.0 * u));
        let rate = 30.0 * u.powi(2) * (1.0 - u).powi(2) / self.duration;
        let ds = self.to.scale - self.from.scale;
        let dt = self.to.turn - self.from.turn;
        let scale = self.from.scale + ds * smooth;
        let turn = self.from.turn + dt * smooth;
        let position = effect_position(scale, turn).ok_or("invalid sampled chart state")?;
        let m = Complex64::from_polar((-scale).exp(), -turn);
        // c=P(m), dm/dτ=−m(dS/dτ+i dT/dτ).
        let velocity = -m * (1.0 - m) / 2.0 * Complex64::new(ds, dt) * rate;
        if !velocity.norm().is_finite() {
            return Err("invalid reference velocity".into());
        }
        Ok(SteeringState { position, velocity })
    }

    /// Finite sampled speed screen, not a continuous bound or force proof.
    pub fn sampled_peak_speed(
        &self,
        intervals: u32,
        config: &ManifoldConfig,
    ) -> Result<f64, String> {
        if intervals == 0 {
            return Err("expected nonzero sample count".into());
        }
        (0..=intervals).try_fold(0.0_f64, |peak, i| {
            let state = self.sample(self.duration * f64::from(i) / f64::from(intervals))?;
            let g = induced_metric(state.position, config)?;
            let (x, y) = (state.velocity.re, state.velocity.im);
            let speed = (x * (g[0][0] * x + g[0][1] * y)
                + y * (g[1][0] * x + g[1][1] * y)).sqrt();
            if !speed.is_finite() {
                return Err("invalid Map Surface speed".into());
            }
            Ok(peak.max(speed))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(id: u64, frequency_hz: f64) -> CycleMode {
        CycleMode {
            id,
            frequency_hz,
            phase: 0.0,
            strength: 1.0,
            confidence: 0.95,
            channel_support: 1.0,
            age: 50,
            missing_observations: 0,
            frequency_slope: 0.0,
            frequency_uncertainty: 0.0,
        }
    }

    fn relation() -> CycleRelation {
        CycleRelation {
            i_id: 10,
            j_id: 20,
            m: 4,
            n: 3,
            freq_residual: 0.0,
            generalized_phase: 1.2,
            phase_stability: 0.03,
        }
    }

    #[test]
    fn ratio_order_and_orientation() {
        let (a, b) = (mode(10, 3.0), mode(20, 4.0));
        let gate = EvidenceGate::default();
        let target = gate.target(&relation(), &a, &b).unwrap();
        assert_eq!((target.numerator(), target.order()), (3, 4));
        assert!((target.turn() - PI / 2.0).abs() < 1.0e-12);
        let reciprocal = gate.target(&relation(), &b, &a).unwrap();
        assert_eq!((reciprocal.numerator(), reciprocal.order()), (1, 3));
        assert_eq!(SpectralTarget::from_ratio(6, 8), Some(target));
        assert_eq!(SpectralTarget::from_ratio(7, 4), Some(target));
        assert!(SpectralTarget::from_ratio(4, 2).is_none());
        assert!(SpectralTarget::from_ratio(0, 2).is_none());
        assert!(SpectralTarget::from_ratio(2, 0).is_none());
    }

    #[test]
    fn weak_missing_or_inconsistent_evidence_is_rejected() {
        let (mut a, b) = (mode(10, 3.0), mode(20, 4.0));
        let mut r = relation();
        let gate = EvidenceGate::default();
        a.missing_observations = 1;
        assert!(gate.target(&r, &a, &b).is_none());
        a.missing_observations = 0;
        a.confidence = 0.5;
        assert!(gate.target(&r, &a, &b).is_none());
        a.confidence = 0.95;
        r.phase_stability = 0.5;
        assert!(gate.target(&r, &a, &b).is_none());
        r.phase_stability = 0.03;
        a.frequency_hz = 3.2;
        assert!(gate.target(&r, &a, &b).is_none());
        a.frequency_hz = 3.0;
        a.id = 99;
        assert!(gate.target(&r, &a, &b).is_none());
        a.id = 10;
        r.generalized_phase = f64::NAN;
        assert!(gate.target(&r, &a, &b).is_none());
    }

    #[test]
    fn target_and_chart_guards() {
        let target = SpectralTarget::from_ratio(2, 3).unwrap();
        // Deep scale used in the motivating 2:3 interaction.
        let c = target.position(-0.615).unwrap();
        let point = coordinates(c).unwrap();
        assert!((point.scale + 0.615).abs() < 1e-12);
        assert!((point.turn - target.turn()).abs() < 1e-12);
        assert!(target.position(0.0).is_none());
        assert!(target.position(f64::NAN).is_none());
        assert!(target.position(-100.0).is_none());
        assert!(SpectralTarget::from_ratio(1, 8).unwrap().position(-0.5).is_none());
    }

    #[test]
    fn acquisition_cannot_wrap_or_cross_map_wall() {
        let _guard = crate::distance_field::global_test_mutex().lock()
            .unwrap_or_else(|error| error.into_inner());
        let cfg = ManifoldConfig::default();
        // Both endpoints valid, but passing π at this fixed radius leaves
        // |c|<2. The tempting short wrap across zero is also inadmissible.
        let s = -2.2_f64.ln();
        let start = SteeringState {
            position: effect_position(s, PI / 2.0).unwrap(),
            velocity: Complex64::default(),
        };
        let target = SpectralTarget::from_ratio(1, 4).unwrap();
        assert!(target.position(s).is_some());
        assert!(SpectralPath::acquire(start, target, 1.0, 100.0, &cfg).is_err());
        let mut moving = start;
        moving.velocity = Complex64::new(0.01, 0.0);
        assert!(SpectralPath::acquire(moving, target, 0.0, 100.0, &cfg).is_err());
    }

    #[test]
    fn acquire_then_sweep_preserves_contour_and_matches_analytic_velocity() {
        // Use the existing analytic provider fixture rather than assuming a
        // raster asset remains loaded by another test.
        crate::geometry_provider::with_test_plane(|| {
        let cfg = ManifoldConfig::default();
        let target = SpectralTarget::from_ratio(2, 3).unwrap();
        let start = SteeringState {
            position: effect_position(-0.10, PI).unwrap(),
            velocity: Complex64::default(),
        };
        let path = SpectralPath::acquire(start, target, 1.0, 100.0, &cfg).unwrap();
        assert_eq!(path.sample(0.0).unwrap().position, start.position);
        let end = path.sample(path.duration()).unwrap();
        assert_eq!(end.velocity, Complex64::default());
        assert!((coordinates(end.position).unwrap().turn - target.turn()).abs() < 1e-10);
        for i in 0..=32 {
            let t = path.duration() * f64::from(i) / 32.0;
            assert!((coordinates(path.sample(t).unwrap().position).unwrap().scale + 0.10).abs() < 1e-10);
        }
        let radial = SpectralPath::locked_scale(end, target, -0.20, 100.0, &cfg).unwrap();
        for i in 0..=32 {
            let t = radial.duration() * f64::from(i) / 32.0;
            assert!((coordinates(radial.sample(t).unwrap().position).unwrap().turn - target.turn()).abs() < 1e-10);
        }
        let t = radial.duration() * 0.5;
        let h = radial.duration() * 1e-5;
        let fd = (radial.sample(t + h).unwrap().position - radial.sample(t - h).unwrap().position) / (2.0 * h);
        assert!((fd - radial.sample(t).unwrap().velocity).norm() < 1e-6 * (1.0 + fd.norm()));
        assert!(radial.sampled_peak_speed(4099, &cfg).unwrap() <= 100.0);
        assert!(radial.sample(f64::NAN).is_err());
        });
    }
}
