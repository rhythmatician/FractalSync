//! Geometry-aware scalar control-point authoring with compiler-owned C³ joins.
//!
//! A visible segment supplies the four ordinary cubic Bézier control points
//! `(time, value)`. Time is a strictly monotone cubic T(u). Values live in the
//! selected linear, logarithmic or unwrapped coordinate. The compiler reads the
//! neighboring cubics' endpoint jets in the saved clock, shares their velocity,
//! and reconciles acceleration/jerk locally with inverse-duration weights.
//! A degree-seven value polynomial Q(u) then has those shared physical-clock
//! jets, composed with T(u). A lone cubic, or a C³-compatible cubic chain, is
//! unchanged. In other cases only hidden higher-order coefficients change;
//! endpoint positions and the two visible cubic tangent controls remain exact.
//!
//! This is local C³ reconciliation, not a minimum-snap variational solver.
//! No user-authored acceleration/jerk values, smoothing thresholds or sampled
//! curves are serialized. CompiledSpline provides whole-polynomial bounds.

use crate::choreography_routing::Bounds;
use crate::project_spline::{
    CompiledSpline, EndpointContinuation, JetNode, Spline, SplineCoordinate,
};
use crate::project_transport::AutomationClock;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const VERSION: &str = "scalar-bezier/1";
const MAX_NODES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BezierHandle {
    pub time: f64,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BezierNode {
    pub id: String,
    pub time: f64,
    /// Value in the persisted authoring coordinate, including ln(value).
    pub value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incoming: Option<BezierHandle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outgoing: Option<BezierHandle>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BezierCurve {
    pub time_coordinate: AutomationClock,
    pub coordinate: SplineCoordinate,
    pub nodes: Vec<BezierNode>,
}

/// One monotone cubic clock, shared by scalar and Map control-point compilers.
/// Endpoint control reaches are positive; the two inner times may coincide.
#[derive(Clone, Debug)]
pub struct CubicTime {
    controls: [f64; 4],
    normalized: [f64; 4],
    width: f64,
}

impl CubicTime {
    pub fn new(controls: [f64; 4]) -> Result<Self, String> {
        if controls.iter().any(|v| !v.is_finite())
            || !(controls[0] < controls[1]
                && controls[1] <= controls[2]
                && controls[2] < controls[3])
        {
            return Err("Bézier time controls require t0 < t1 <= t2 < t3; handles cannot reverse time or collapse at a node".into());
        }
        let width = controls[3] - controls[0];
        if !width.is_finite() || width <= 0.0 {
            return Err("Bézier time span exceeds finite arithmetic".into());
        }
        let minimum_speed = 1.5 * (controls[1] - controls[0]).min(controls[3] - controls[2]);
        if !minimum_speed.is_finite() || minimum_speed <= 0.0 || !minimum_speed.recip().is_finite()
        {
            return Err("Bézier handle reach is too small for finite clock derivatives".into());
        }
        let result = Self {
            normalized: [
                0.0,
                (controls[1] - controls[0]) / width,
                (controls[2] - controls[0]) / width,
                1.0,
            ],
            controls,
            width,
        };
        if !(0.0 < result.normalized[1]
            && result.normalized[1] <= result.normalized[2]
            && result.normalized[2] < 1.0)
        {
            return Err(
                "Bézier control times are indistinguishable after span normalization".into(),
            );
        }
        let (minimum, maximum) = result.derivative_bounds();
        if minimum <= 0.0
            || !minimum.recip().is_finite()
            || maximum.iter().any(|value| !value.is_finite())
        {
            return Err("Bézier time derivatives exceed finite arithmetic".into());
        }
        Ok(result)
    }

    pub fn jet(&self, u: f64) -> [f64; 4] {
        let normalized = cubic_jet(self.normalized, u);
        [
            if u == 0.0 {
                self.controls[0]
            } else if u == 1.0 {
                self.controls[3]
            } else {
                self.controls[0] + self.width * normalized[0]
            },
            self.width * normalized[1],
            self.width * normalized[2],
            self.width * normalized[3],
        ]
    }

    /// Safeguarded Newton/bisection. The same saved clock always produces the
    /// same parameter; no previous playback position or iterative state is used.
    pub fn parameter(&self, time: f64) -> Result<f64, String> {
        if !time.is_finite() || time < self.controls[0] || time > self.controls[3] {
            return Err("Bézier time is outside its segment".into());
        }
        if time == self.controls[0] {
            return Ok(0.0);
        }
        if time == self.controls[3] {
            return Ok(1.0);
        }
        let target = (time - self.controls[0]) / self.width;
        let (mut low, mut high, mut u) = (0.0, 1.0, target);
        for _ in 0..80 {
            let jet = cubic_jet(self.normalized, u);
            if jet[0] == target {
                return Ok(u);
            }
            if jet[0] < target {
                low = u;
            } else {
                high = u;
            }
            let middle = low + (high - low) * 0.5;
            if middle == low || middle == high {
                return Ok(middle);
            }
            let newton = u - (jet[0] - target) / jet[1];
            u = if newton.is_finite() && newton > low && newton < high {
                newton
            } else {
                middle
            };
        }
        Ok(low + (high - low) * 0.5)
    }

    pub fn controls(&self) -> [f64; 4] {
        self.controls
    }

    /// Positive lower speed and absolute upper derivative estimates for clock
    /// composition, with an arithmetic guard. These are not a formal interval
    /// proof for the platform's floating-point implementation.
    pub fn derivative_bounds(&self) -> (f64, [f64; 3]) {
        let differences = [
            self.normalized[1],
            self.normalized[2] - self.normalized[1],
            1.0 - self.normalized[2],
        ];
        let guard = 64.0 * f64::EPSILON;
        let minimum =
            (self.width * (1.5 * differences[0].min(differences[2])) * (1.0 - guard)).next_down();
        let upper = |value: f64| {
            if value == 0.0 {
                0.0
            } else {
                (value * (1.0 + guard)).next_up()
            }
        };
        let maximum = upper(self.width * (3.0 * differences.into_iter().fold(0.0, f64::max)));
        (
            minimum,
            [
                maximum,
                upper(self.jet(0.0)[2].abs().max(self.jet(1.0)[2].abs())),
                upper(self.jet(0.0)[3].abs()),
            ],
        )
    }
}

/// Analytic cubic derivatives with respect to its normalized parameter.
pub fn cubic_jet(controls: [f64; 4], u: f64) -> [f64; 4] {
    let v = 1.0 - u;
    let mix = |a: f64, b: f64| if a == b { a } else { a * v + b * u };
    let a = mix(controls[0], controls[1]);
    let b = mix(controls[1], controls[2]);
    let c = mix(controls[2], controls[3]);
    let d = [
        controls[1] - controls[0],
        controls[2] - controls[1],
        controls[3] - controls[2],
    ];
    [
        if u == 0.0 {
            controls[0]
        } else if u == 1.0 {
            controls[3]
        } else {
            mix(mix(a, b), mix(b, c))
        },
        3.0 * (d[0] * v * v + 2.0 * d[1] * u * v + d[2] * u * u),
        6.0 * ((d[1] - d[0]) * v + (d[2] - d[1]) * u),
        6.0 * (d[2] - 2.0 * d[1] + d[0]),
    ]
}

/// Chain rule from saved-clock jets to a normalized Bézier parameter.
pub fn clock_to_parameter(jet: [f64; 4], time: [f64; 4]) -> [f64; 4] {
    [
        jet[0],
        jet[1] * time[1],
        jet[2] * time[1] * time[1] + jet[1] * time[2],
        jet[3] * time[1] * time[1] * time[1] + 3.0 * jet[2] * time[1] * time[2] + jet[1] * time[3],
    ]
}

pub fn parameter_to_clock(jet: [f64; 4], time: [f64; 4]) -> Result<[f64; 4], String> {
    if jet.iter().chain(time.iter()).any(|v| !v.is_finite()) || time[1] <= 0.0 {
        return Err(
            "Bézier parameterization needs finite jets and a positive time derivative".into(),
        );
    }
    let velocity = jet[1] / time[1];
    let acceleration = (jet[2] - velocity * time[2]) / time[1] / time[1];
    let jerk = (jet[3] - 3.0 * acceleration * time[1] * time[2] - velocity * time[3])
        / time[1]
        / time[1]
        / time[1];
    let result = [jet[0], velocity, acceleration, jerk];
    if result.iter().any(|v| !v.is_finite()) {
        return Err("Bézier clock derivatives exceed finite arithmetic".into());
    }
    Ok(result)
}

/// Local inverse-duration weighting. Adjacent short spans have greater weight;
/// normalizing before multiplying avoids overflow in width*derivative products.
pub fn reconcile_derivative(left: f64, right: f64, left_width: f64, right_width: f64) -> f64 {
    if left == right {
        return left;
    }
    let scale = left_width.max(right_width);
    let l = left_width / scale;
    let r = right_width / scale;
    left * (r / (l + r)) + right * (l / (l + r))
}

pub fn compatible_velocity(left: f64, right: f64) -> bool {
    (left - right).abs() <= 64.0 * f64::EPSILON * (1.0 + left.abs().max(right.abs()))
}

impl BezierCurve {
    pub fn validate_shape(&self, bounds: &Bounds) -> Result<(), String> {
        if !bounds.min.is_finite() || !bounds.max.is_finite() || bounds.min > bounds.max {
            return Err("invalid Bézier physical bounds".into());
        }
        if self.coordinate == SplineCoordinate::NaturalLog && bounds.min <= 0.0 {
            return Err("logarithmic Bézier authoring requires positive physical bounds".into());
        }
        if self.nodes.is_empty() || self.nodes.len() > MAX_NODES {
            return Err(format!("Bézier authoring requires 1..{MAX_NODES} nodes"));
        }
        let mut identities = BTreeSet::new();
        for (index, node) in self.nodes.iter().enumerate() {
            if node.id.trim().is_empty()
                || node.id.trim() != node.id
                || node.id.chars().any(char::is_control)
                || !identities.insert(&node.id)
            {
                return Err("Bézier node IDs must be valid, nonempty and unique".into());
            }
            if !node.time.is_finite()
                || node.time < 0.0
                || (index > 0 && node.time <= self.nodes[index - 1].time)
            {
                return Err(
                    "Bézier node times must be finite, nonnegative and increase strictly".into(),
                );
            }
            check_value(physical_value(self.coordinate, node.value)?, bounds)?;
            if (index == 0) != node.incoming.is_none()
                || (index + 1 == self.nodes.len()) != node.outgoing.is_none()
            {
                return Err("Bézier nodes need one control on each adjoining span and no unused outer controls".into());
            }
            for handle in node.incoming.iter().chain(&node.outgoing) {
                if !handle.time.is_finite() || !handle.value.is_finite() {
                    return Err("Bézier control points must have finite coordinates".into());
                }
                // Controls may lie outside destination bounds if the entire
                // compiled curve stays inside. They must remain representable
                // in the chosen physical geometry for editing and projection.
                physical_value(self.coordinate, handle.value)?;
            }
        }
        for pair in self.nodes.windows(2) {
            CubicTime::new([
                pair[0].time,
                pair[0].outgoing.as_ref().unwrap().time,
                pair[1].incoming.as_ref().unwrap().time,
                pair[1].time,
            ])?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum Piece {
    Parametric {
        start: f64,
        end: f64,
        time: CubicTime,
        values: CompiledSpline,
    },
    Tail {
        start: f64,
        end: f64,
        values: CompiledSpline,
    },
}

impl Piece {
    fn start(&self) -> f64 {
        match self {
            Self::Parametric { start, .. } | Self::Tail { start, .. } => *start,
        }
    }
    fn end(&self) -> f64 {
        match self {
            Self::Parametric { end, .. } | Self::Tail { end, .. } => *end,
        }
    }
    fn coordinate_jet(&self, clock: f64) -> Result<[f64; 4], String> {
        match self {
            Self::Parametric { time, values, .. } => {
                let u = time.parameter(clock)?;
                parameter_to_clock(values.coordinate_jet_stable(u)?, time.jet(u))
            }
            Self::Tail { start, values, .. } => values.coordinate_jet_stable(clock - *start),
        }
    }
    fn coordinate_hulls(&self) -> Vec<[f64; 2]> {
        match self {
            Self::Parametric { values, .. } | Self::Tail { values, .. } => {
                values.coordinate_hulls()
            }
        }
    }
    fn is_constant(&self) -> bool {
        match self {
            Self::Parametric { values, .. } | Self::Tail { values, .. } => values
                .maximum_coordinate_derivatives()
                .is_ok_and(|v| v == [0.0; 3]),
        }
    }
}

/// Immutable, bounds-certified runtime trajectory. Authored control points are
/// retained by the document; the compiler's node jets and coefficients are not.
#[derive(Clone, Debug)]
pub struct CompiledBezier {
    coordinate: SplineCoordinate,
    duration: f64,
    bounds: Bounds,
    nodes: Vec<JetNode>,
    pieces: Vec<Piece>,
}

impl CompiledBezier {
    pub fn compile(curve: &BezierCurve, bounds: &Bounds, duration: f64) -> Result<Self, String> {
        curve.validate_shape(bounds)?;
        if !duration.is_finite() || duration <= 0.0 || curve.nodes.last().unwrap().time > duration {
            return Err("Bézier duration must be positive and contain every node".into());
        }
        let mut times = Vec::with_capacity(curve.nodes.len().saturating_sub(1));
        let mut reference = Vec::with_capacity(times.capacity());
        for pair in curve.nodes.windows(2) {
            let out = pair[0].outgoing.as_ref().unwrap();
            let incoming = pair[1].incoming.as_ref().unwrap();
            let time = CubicTime::new([pair[0].time, out.time, incoming.time, pair[1].time])?;
            let controls = [pair[0].value, out.value, incoming.value, pair[1].value];
            reference.push([
                parameter_to_clock(cubic_jet(controls, 0.0), time.jet(0.0))?,
                parameter_to_clock(cubic_jet(controls, 1.0), time.jet(1.0))?,
            ]);
            times.push(time);
        }
        let mut nodes = Vec::with_capacity(curve.nodes.len());
        for (index, node) in curve.nodes.iter().enumerate() {
            let jet = if reference.is_empty() {
                [node.value, 0.0, 0.0, 0.0]
            } else if index == 0 {
                reference[0][0]
            } else if index == curve.nodes.len() - 1 {
                reference[index - 1][1]
            } else {
                let left = reference[index - 1][1];
                let right = reference[index][0];
                if !compatible_velocity(left[1], right[1]) {
                    return Err(format!("Bézier node {} requires aligned incoming/outgoing handles to share a continuous velocity",node.id));
                }
                let left_width = node.time - curve.nodes[index - 1].time;
                let right_width = curve.nodes[index + 1].time - node.time;
                std::array::from_fn(|order| {
                    if order == 0 {
                        node.value
                    } else {
                        reconcile_derivative(left[order], right[order], left_width, right_width)
                    }
                })
            };
            if jet.iter().any(|v| !v.is_finite()) {
                return Err("Bézier reconciled derivatives exceed finite arithmetic".into());
            }
            nodes.push(JetNode {
                id: node.id.clone(),
                time: node.time,
                value: node.value,
                velocity: jet[1],
                acceleration: jet[2],
                jerk: jet[3],
            });
        }
        let mut pieces = Vec::with_capacity(nodes.len() + 1);
        if nodes[0].time > 0.0 {
            pieces.push(compile_tail(
                &nodes[0],
                0.0,
                nodes[0].time,
                curve.coordinate,
                bounds,
            )?);
        }
        for (index, time) in times.into_iter().enumerate() {
            let left = clock_to_parameter(nodes[index].jet(), time.jet(0.0));
            let right = clock_to_parameter(nodes[index + 1].jet(), time.jet(1.0));
            if left.iter().chain(&right).any(|v| !v.is_finite()) {
                return Err("Bézier parameter derivatives exceed finite arithmetic".into());
            }
            let values = CompiledSpline::compile(
                &Spline {
                    time_coordinate: AutomationClock::SongSeconds,
                    coordinate: curve.coordinate,
                    continuation: EndpointContinuation::Taylor,
                    nodes: vec![jet_node("left", 0.0, left), jet_node("right", 1.0, right)],
                },
                bounds,
                1.0,
            )?;
            validate_composed_derivatives(&values, &time)?;
            pieces.push(Piece::Parametric {
                start: nodes[index].time,
                end: nodes[index + 1].time,
                time,
                values,
            });
        }
        let last = nodes.last().unwrap();
        if last.time < duration {
            pieces.push(compile_tail(
                last,
                last.time,
                duration,
                curve.coordinate,
                bounds,
            )?);
        }
        Ok(Self {
            coordinate: curve.coordinate,
            duration,
            bounds: bounds.clone(),
            nodes,
            pieces,
        })
    }

    pub fn evaluate(&self, time: f64) -> Result<f64, String> {
        let value = physical_value(self.coordinate, self.coordinate_jet(time)?[0])?;
        check_value(value, &self.bounds)?;
        Ok(value)
    }

    /// Physical value and analytic rate after the scalar Bézier clock map.
    pub fn value_and_rate(&self, time: f64) -> Result<[f64; 2], String> {
        let value = self.evaluate(time)?;
        let rate = self.coordinate_jet(time)?[1]
            * if self.coordinate == SplineCoordinate::NaturalLog {
                value
            } else {
                1.0
            };
        if !rate.is_finite() {
            return Err("nonfinite scalar Bézier derivative".into());
        }
        Ok([value, rate])
    }

    /// Derivatives in the persisted authoring coordinate and saved clock.
    pub fn coordinate_jet(&self, time: f64) -> Result<[f64; 4], String> {
        self.validate_time(time)?;
        let index = self.nodes.partition_point(|node| node.time < time);
        if let Some(node) = self.nodes.get(index).filter(|node| node.time == time) {
            return Ok(node.jet());
        }
        let piece = self.piece_at(time)?;
        piece.coordinate_jet(time)
    }

    /// Physical-value derivative estimate in the saved clock.
    pub fn maximum_physical_speed(&self) -> Result<f64, String> {
        let mut maximum = 0.0_f64;
        for piece in &self.pieces {
            let v = match piece {
                Piece::Parametric { time, values, .. } => {
                    let (minimum, _) = time.derivative_bounds();
                    if !minimum.is_finite() || minimum <= 0.0 {
                        return Err("invalid scalar clock speed bound".into());
                    }
                    values.maximum_coordinate_derivatives()?[0] / minimum
                }
                Piece::Tail { values, .. } => values.maximum_coordinate_derivatives()?[0],
            };
            maximum = maximum.max(v);
        }
        if self.coordinate == SplineCoordinate::NaturalLog {
            maximum *= self.bounds.max;
        }
        if !maximum.is_finite() {
            return Err("nonfinite scalar Bézier speed bound".into());
        }
        Ok(maximum)
    }
    pub fn shared_jets(&self) -> &[JetNode] {
        &self.nodes
    }

    pub fn coordinate_hulls(&self) -> Vec<[f64; 2]> {
        self.pieces
            .iter()
            .flat_map(Piece::coordinate_hulls)
            .collect()
    }

    pub fn has_explicit_zero_jet(&self, time: f64) -> bool {
        if self.validate_time(time).is_err() {
            return false;
        }
        if let Some(node) = self.nodes.iter().find(|node| node.time == time) {
            return node.has_zero_derivatives();
        }
        self.piece_at(time).is_ok_and(Piece::is_constant)
    }

    fn validate_time(&self, time: f64) -> Result<(), String> {
        if !time.is_finite() || time < 0.0 || time > self.duration {
            return Err("Bézier evaluation time is outside its certified duration".into());
        }
        Ok(())
    }

    fn piece_at(&self, time: f64) -> Result<&Piece, String> {
        self.validate_time(time)?;
        let index = self
            .pieces
            .partition_point(|piece| piece.start() <= time)
            .saturating_sub(1);
        self.pieces
            .get(index)
            .filter(|piece| time <= piece.end())
            .ok_or_else(|| "missing Bézier compiled interval".into())
    }
}

fn physical_value(coordinate: SplineCoordinate, value: f64) -> Result<f64, String> {
    if !value.is_finite() {
        return Err("Bézier coordinate must be finite".into());
    }
    let physical = match coordinate {
        SplineCoordinate::NaturalLog => value.exp(),
        _ => value,
    };
    if !physical.is_finite() || (coordinate == SplineCoordinate::NaturalLog && physical <= 0.0) {
        return Err("Bézier coordinate cannot be represented as a finite physical value".into());
    }
    Ok(physical)
}

fn check_value(value: f64, bounds: &Bounds) -> Result<(), String> {
    if value < bounds.min || value > bounds.max {
        Err("Bézier node/value is outside physical bounds".into())
    } else {
        Ok(())
    }
}

fn jet_node(id: &str, time: f64, jet: [f64; 4]) -> JetNode {
    JetNode {
        id: id.into(),
        time,
        value: jet[0],
        velocity: jet[1],
        acceleration: jet[2],
        jerk: jet[3],
    }
}

fn compile_tail(
    node: &JetNode,
    start: f64,
    end: f64,
    coordinate: SplineCoordinate,
    bounds: &Bounds,
) -> Result<Piece, String> {
    let mut local = node.clone();
    local.time -= start;
    let values = CompiledSpline::compile(
        &Spline {
            time_coordinate: AutomationClock::SongSeconds,
            coordinate,
            continuation: EndpointContinuation::Taylor,
            nodes: vec![local],
        },
        bounds,
        end - start,
    )?;
    Ok(Piece::Tail { start, end, values })
}

fn validate_composed_derivatives(values: &CompiledSpline, time: &CubicTime) -> Result<(), String> {
    let q = values.maximum_coordinate_derivatives()?;
    if q == [0.0; 3] {
        return Ok(());
    }
    let (minimum, t) = time.derivative_bounds();
    let velocity = q[0] / minimum;
    let acceleration = (q[1] + velocity * t[1]) / minimum / minimum;
    let jerk =
        (q[2] + 3.0 * acceleration * t[0] * t[1] + velocity * t[2]) / minimum / minimum / minimum;
    if [velocity, acceleration, jerk]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err(
            "Bézier composed derivatives exceed finite arithmetic; increase the time reach".into(),
        );
    }
    Ok(())
}
