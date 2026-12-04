//! Native project splines with shared value/velocity/acceleration/jerk knots.
//!
//! Each interior span is the degree-seven Hermite interpolant of its two
//! endpoint jets. Sharing all four jet components makes the coordinate curve
//! C³, without forcing motion to stop at every knot. This is a new authored
//! representation: legacy `Envelope::Septic` still interpolates physical values
//! and must not be reinterpreted as logarithmic interpolation.
//!
//! `time_coordinate` names the independent variable. All derivatives are with
//! respect to that clock, not normalized span progress. `NaturalLog` stores
//! ln(physical value) and its derivatives; `UnwrappedRadians` deliberately does
//! not wrap at ±π. A tempo change needs separate validation when a score-clock
//! spline is composed with a piecewise-affine transport.
//!
//! Compilation certifies the entire finite project interval using Bernstein
//! convex hulls and subdivision. Basic coefficient/subdivision arithmetic has
//! outward-rounded enclosures. Logarithmic output additionally uses monotonic
//! `f64::exp` with a one-ULP outward guard and a checked evaluation boundary;
//! this is not a formal accuracy proof of the platform transcendental library.
//! An inconclusive certificate is an error, never permission to accept sampled
//! extrema. No clipping or tangent alteration is used to repair an overshoot.

use crate::choreography_routing::Bounds;
use crate::project_transport::AutomationClock;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ops::{Add, Div, Mul, Neg, Sub};

const MAX_CERTIFICATE_DEPTH: u8 = 32;
const MAX_CERTIFICATE_SUBDIVISIONS: usize = 65_536;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SplineCoordinate {
    Linear,
    NaturalLog,
    UnwrappedRadians,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EndpointContinuation {
    /// Constant continuation. Both outer knots must have zero first three
    /// derivatives, including when they coincide with the project endpoints.
    Hold,
    /// Continue the endpoint's cubic Taylor polynomial as far as the finite
    /// project boundary. Those extra spans receive the same bounds certificate.
    Taylor,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JetNode {
    pub id: String,
    pub time: f64,
    pub value: f64,
    pub velocity: f64,
    pub acceleration: f64,
    pub jerk: f64,
}

impl JetNode {
    pub fn jet(&self) -> [f64; 4] {
        [self.value, self.velocity, self.acceleration, self.jerk]
    }

    pub fn has_zero_derivatives(&self) -> bool {
        self.velocity == 0.0 && self.acceleration == 0.0 && self.jerk == 0.0
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Spline {
    pub time_coordinate: AutomationClock,
    pub coordinate: SplineCoordinate,
    pub continuation: EndpointContinuation,
    pub nodes: Vec<JetNode>,
}

impl Spline {
    /// Validate the serialized shape without guessing the project's duration.
    /// In particular, this does not invent a Taylor continuation interval.
    /// Only `CompiledSpline::compile` certifies the actual playback domain.
    pub fn validate_shape(&self, bounds: &Bounds) -> Result<(), String> {
        if !bounds.min.is_finite() || !bounds.max.is_finite() || bounds.min > bounds.max {
            return Err("invalid spline physical bounds".into());
        }
        if self.coordinate == SplineCoordinate::NaturalLog && bounds.min <= 0.0 {
            return Err("natural-log spline requires strictly positive physical bounds".into());
        }
        let first = self
            .nodes
            .first()
            .ok_or("spline requires at least one node")?;
        let last = self.nodes.last().expect("nonempty checked above");
        let mut ids = BTreeSet::new();
        let mut previous_time = None;
        for node in &self.nodes {
            if node.id.trim().is_empty()
                || node.id.trim() != node.id
                || node.id.chars().any(char::is_control)
                || !ids.insert(node.id.as_str())
            {
                return Err("spline node IDs must be valid, nonempty and unique".into());
            }
            if !node.time.is_finite() || node.time < 0.0 {
                return Err(format!(
                    "spline node {} has an invalid clock position",
                    node.id
                ));
            }
            if previous_time.is_some_and(|time| node.time <= time) {
                return Err("spline node times must increase strictly".into());
            }
            previous_time = Some(node.time);
            if node.jet().iter().any(|value| !value.is_finite()) {
                return Err(format!("spline node {} has a nonfinite jet", node.id));
            }
            check_physical_value(physical_value(self.coordinate, node.value), bounds)
                .map_err(|reason| format!("spline node {}: {reason}", node.id))?;
        }
        if self.continuation == EndpointContinuation::Hold
            && (!first.has_zero_derivatives() || !last.has_zero_derivatives())
        {
            return Err("hold continuation requires zero velocity, acceleration and jerk at both outer nodes".into());
        }
        Ok(())
    }
}

/// A validated spline. Span lookup is logarithmic; evaluation does not parse,
/// validate, solve a system, or scan the knot list.
#[derive(Clone, Debug)]
pub struct CompiledSpline {
    coordinate: SplineCoordinate,
    bounds: Bounds,
    duration: f64,
    pieces: Vec<BezierPiece>,
    knots: Vec<(f64, [f64; 4])>,
}

impl CompiledSpline {
    /// `duration` is expressed in `spline.time_coordinate`, and defines the
    /// closed interval [0, duration]. Taylor continuation is never unbounded.
    pub fn compile(spline: &Spline, bounds: &Bounds, duration: f64) -> Result<Self, String> {
        if !duration.is_finite() || duration <= 0.0 {
            return Err("spline duration must be finite and positive".into());
        }
        spline.validate_shape(bounds)?;
        let first = spline.nodes.first().expect("nonempty checked above");
        let last = spline.nodes.last().expect("nonempty checked above");
        if last.time > duration {
            return Err(format!(
                "spline node {} is outside its clock duration",
                last.id
            ));
        }

        let mut pieces = Vec::with_capacity(spline.nodes.len() + 1);
        let mut subdivisions = MAX_CERTIFICATE_SUBDIVISIONS;
        if first.time > 0.0 {
            pieces.push(continuation_piece(
                first,
                0.0,
                first.time,
                true,
                spline.coordinate,
                bounds,
                &mut subdivisions,
            )?);
        }
        for nodes in spline.nodes.windows(2) {
            pieces.push(hermite_piece(
                &nodes[0],
                &nodes[1],
                spline.coordinate,
                bounds,
                &mut subdivisions,
            )?);
        }
        if last.time < duration {
            pieces.push(continuation_piece(
                last,
                last.time,
                duration,
                false,
                spline.coordinate,
                bounds,
                &mut subdivisions,
            )?);
        }
        debug_assert!(!pieces.is_empty());
        Ok(Self {
            coordinate: spline.coordinate,
            bounds: bounds.clone(),
            duration,
            pieces,
            knots: spline
                .nodes
                .iter()
                .map(|node| (node.time, node.jet()))
                .collect(),
        })
    }

    /// Evaluate a physical value. Unwrapped angular coordinates stay unwrapped.
    /// Times outside the certified project domain are rejected.
    pub fn evaluate(&self, time: f64) -> Result<f64, String> {
        let piece = self.piece_at(time)?;
        let coordinate = piece.value(time);
        let value = physical_value(self.coordinate, coordinate);
        check_physical_value(value, &self.bounds)?;
        Ok(value)
    }

    /// Physical value and its analytic first derivative in the saved clock.
    pub fn value_and_rate(&self, time: f64) -> Result<[f64; 2], String> {
        let value = self.evaluate(time)?;
        let rate = self.coordinate_jet(time)?[1]
            * if self.coordinate == SplineCoordinate::NaturalLog {
                value
            } else {
                1.0
            };
        if !rate.is_finite() {
            return Err("nonfinite scalar spline derivative".into());
        }
        Ok([value, rate])
    }

    /// `[value, d/dt, d²/dt², d³/dt³]` in the authored coordinate and clock.
    /// These are analytic polynomial derivatives, not finite differences.
    pub fn coordinate_jet(&self, time: f64) -> Result<[f64; 4], String> {
        self.piece_at(time)?.jet(time)
    }

    /// Evaluate the same Hermite polynomial from its endpoint jets, centered
    /// at the nearer endpoint. This opt-in evaluator avoids cancellation from
    /// repeatedly differencing absolute Bernstein controls on very small
    /// spans. Existing scalar and Map-path/1 evaluation stays unchanged.
    pub fn coordinate_jet_stable(&self, time: f64) -> Result<[f64; 4], String> {
        let result = self.piece_at(time)?.stable_jet(time)?;
        check_physical_value(physical_value(self.coordinate, result[0]), &self.bounds)?;
        Ok(result)
    }

    /// Conservative coordinate ranges for every compiled polynomial piece.
    /// These are Bernstein convex hulls, with the same outward-rounded
    /// coefficient enclosures used by the bounds certificate. They are useful
    /// when another typed destination needs to certify a whole trajectory,
    /// rather than trusting a finite set of sampled values.
    pub fn coordinate_hulls(&self) -> Vec<[f64; 2]> {
        self.pieces
            .iter()
            .map(|piece| piece.coordinate_hull)
            .collect()
    }

    /// Magnitudes of the rounded derivative control coefficients, with a
    /// one-ULP outward guard. Intended for finite-arithmetic checks when
    /// composing a spline with a clock map, not as an interval proof of exact
    /// derivative bounds. These are coordinate derivatives; logarithmic
    /// splines additionally require their physical-output chain rule.
    pub fn maximum_coordinate_derivatives(&self) -> Result<[f64; 3], String> {
        let mut maximum = [0.0_f64; 3];
        for piece in &self.pieces {
            let mut controls = piece.controls;
            for (order, bound) in maximum.iter_mut().enumerate() {
                controls =
                    derivative_controls(controls, piece.degree - order, piece.end - piece.start)?;
                let degree = piece.degree - order - 1;
                let magnitude = controls[..=degree]
                    .iter()
                    .copied()
                    .map(f64::abs)
                    .fold(0.0, f64::max);
                *bound = bound.max(if magnitude == 0.0 {
                    0.0
                } else {
                    magnitude.next_up()
                });
            }
        }
        Ok(maximum)
    }

    /// Physical-value derivative estimate in the saved clock.
    pub fn maximum_physical_speed(&self) -> Result<f64, String> {
        let mut v = self.maximum_coordinate_derivatives()?[0];
        if self.coordinate == SplineCoordinate::NaturalLog {
            v *= self.bounds.max;
        }
        if !v.is_finite() {
            return Err("nonfinite scalar spline speed bound".into());
        }
        Ok(v)
    }

    /// A structural sufficient condition for a zero jet: an explicit zero-jet
    /// knot, a held continuation, or an identically constant span. A stationary
    /// point found by approximate derivative sampling does not qualify.
    pub fn has_explicit_zero_jet(&self, time: f64) -> bool {
        let Ok(piece) = self.piece_at(time) else {
            return false;
        };
        let index = self
            .knots
            .partition_point(|(knot_time, _)| *knot_time < time);
        if let Some((knot_time, jet)) = self.knots.get(index) {
            if *knot_time == time {
                return zero_derivatives(jet);
            }
        }
        piece.constant
    }

    fn piece_at(&self, time: f64) -> Result<&BezierPiece, String> {
        if !time.is_finite() || time < 0.0 || time > self.duration {
            return Err("spline evaluation time is outside its certified duration".into());
        }
        let index = self.pieces.partition_point(|piece| piece.start <= time);
        Ok(&self.pieces[index.saturating_sub(1)])
    }
}

fn zero_derivatives(jet: &[f64; 4]) -> bool {
    jet[1] == 0.0 && jet[2] == 0.0 && jet[3] == 0.0
}

fn physical_value(coordinate: SplineCoordinate, value: f64) -> f64 {
    match coordinate {
        SplineCoordinate::NaturalLog => value.exp(),
        SplineCoordinate::Linear | SplineCoordinate::UnwrappedRadians => value,
    }
}

fn check_physical_value(value: f64, bounds: &Bounds) -> Result<(), String> {
    if !value.is_finite() || value < bounds.min || value > bounds.max {
        Err("spline value is outside physical bounds".into())
    } else {
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct BezierPiece {
    start: f64,
    end: f64,
    degree: usize,
    controls: [f64; 8],
    coordinate_hull: [f64; 2],
    left: [f64; 4],
    right: [f64; 4],
    constant: bool,
}

impl BezierPiece {
    fn stable_jet(&self, time: f64) -> Result<[f64; 4], String> {
        if self.degree != 7 || time == self.start || time == self.end {
            return self.jet(time);
        }
        let h = self.end - self.start;
        let reversed = time - self.start > h * 0.5;
        let orientation = if reversed { -1.0 } else { 1.0 };
        let (mut left, mut right) = if reversed {
            (self.right, self.left)
        } else {
            (self.left, self.right)
        };
        left[1] *= orientation;
        left[3] *= orientation;
        right[1] *= orientation;
        right[3] *= orientation;
        let u = if reversed {
            (self.end - time) / h
        } else {
            (time - self.start) / h
        };
        let h2 = h * h;
        let h3 = h2 * h;
        let q1 = h * left[1];
        let q2 = h2 * left[2] / 2.0;
        let q3 = h3 * left[3] / 6.0;
        let r0 = (right[0] - left[0]) - q1 - q2 - q3;
        let r1 = h * right[1] - q1 - 2.0 * q2 - 3.0 * q3;
        let r2 = h2 * right[2] - 2.0 * q2 - 6.0 * q3;
        let r3 = h3 * right[3] - 6.0 * q3;
        let coefficients = [
            0.0,
            q1,
            q2,
            q3,
            35.0 * r0 - 15.0 * r1 + 2.5 * r2 - r3 / 6.0,
            -84.0 * r0 + 39.0 * r1 - 7.0 * r2 + r3 / 2.0,
            70.0 * r0 - 34.0 * r1 + 6.5 * r2 - r3 / 2.0,
            -20.0 * r0 + 10.0 * r1 - 2.0 * r2 + r3 / 6.0,
        ];
        let mut result = [0.0; 4];
        let mut offset = 0.0;
        for r in (1..=7).rev() {
            offset = offset * u + coefficients[r];
        }
        result[0] = left[0] + u * offset;
        for (order, value) in result.iter_mut().enumerate().skip(1) {
            let mut derivative = 0.0;
            for r in (order..=7).rev() {
                let factor = (0..order).fold(1.0, |f, k| f * (r - k) as f64);
                derivative = derivative * u + factor * coefficients[r];
            }
            *value = derivative * (orientation / h).powi(order as i32);
        }
        if result.iter().any(|x| !x.is_finite()) {
            return Err("spline Hermite jet exceeds finite arithmetic".into());
        }
        Ok(result)
    }

    fn value(&self, time: f64) -> f64 {
        if time == self.start {
            return self.left[0];
        }
        if time == self.end {
            return self.right[0];
        }
        de_casteljau(
            self.controls,
            self.degree,
            (time - self.start) / (self.end - self.start),
        )
    }

    fn jet(&self, time: f64) -> Result<[f64; 4], String> {
        if time == self.start {
            return Ok(self.left);
        }
        if time == self.end {
            return Ok(self.right);
        }
        let h = self.end - self.start;
        let progress = (time - self.start) / h;
        let mut controls = self.controls;
        let mut degree = self.degree;
        let mut jet = [0.0; 4];
        for (order, value) in jet.iter_mut().enumerate() {
            *value = de_casteljau(controls, degree, progress);
            if order < 3 {
                controls = derivative_controls(controls, degree, h)?;
                degree -= 1;
            }
        }
        Ok(jet)
    }
}

fn de_casteljau(mut controls: [f64; 8], degree: usize, progress: f64) -> f64 {
    for width in (1..=degree).rev() {
        for index in 0..width {
            let left = controls[index];
            let right = controls[index + 1];
            // Convex interpolation without a potentially overflowing (right-left).
            // Keep floating residue in the known convex hull; this is not a
            // project-bounds clip and cannot hide a polynomial overshoot.
            controls[index] = if left == right {
                left
            } else {
                ((1.0 - progress) * left + progress * right).clamp(left.min(right), left.max(right))
            };
        }
    }
    controls[0]
}

fn derivative_controls(controls: [f64; 8], degree: usize, h: f64) -> Result<[f64; 8], String> {
    let mut result = [0.0; 8];
    for index in 0..degree {
        result[index] = ((controls[index + 1] - controls[index]) / h) * degree as f64;
        if !result[index].is_finite() {
            return Err("spline derivatives exceed finite interpolation arithmetic".into());
        }
    }
    Ok(result)
}

fn hermite_piece(
    left: &JetNode,
    right: &JetNode,
    coordinate: SplineCoordinate,
    bounds: &Bounds,
    subdivisions: &mut usize,
) -> Result<BezierPiece, String> {
    let h = Enclosed::point(right.time) - Enclosed::point(left.time);
    let h2 = h * h;
    let h3 = h2 * h;
    let p = Enclosed::point(left.value);
    let q = Enclosed::point(right.value);
    let lv = h * Enclosed::point(left.velocity);
    let la = h2 * Enclosed::point(left.acceleration);
    let lj = h3 * Enclosed::point(left.jerk);
    let rv = h * Enclosed::point(right.velocity);
    let ra = h2 * Enclosed::point(right.acceleration);
    let rj = h3 * Enclosed::point(right.jerk);
    let two = Enclosed::point(2.0);
    let three = Enclosed::point(3.0);
    let controls = [
        p,
        p + lv / 7.0,
        p + two * lv / 7.0 + la / 42.0,
        p + three * lv / 7.0 + la / 14.0 + lj / 210.0,
        q - three * rv / 7.0 + ra / 14.0 - rj / 210.0,
        q - two * rv / 7.0 + ra / 42.0,
        q - rv / 7.0,
        q,
    ];
    make_piece(
        left.time,
        right.time,
        controls,
        7,
        left.jet(),
        right.jet(),
        coordinate,
        bounds,
        subdivisions,
    )
}

fn continuation_piece(
    node: &JetNode,
    start: f64,
    end: f64,
    before: bool,
    coordinate: SplineCoordinate,
    bounds: &Bounds,
    subdivisions: &mut usize,
) -> Result<BezierPiece, String> {
    // Zero jets also cover Hold; nonzero jets are allowed only for Taylor by
    // the outer-node validation in compile().
    let h = Enclosed::point(end) - Enclosed::point(start);
    let h2 = h * h;
    let h3 = h2 * h;
    let p = Enclosed::point(node.value);
    let velocity = Enclosed::point(node.velocity);
    let acceleration = Enclosed::point(node.acceleration);
    let jerk = Enclosed::point(node.jerk);
    let hv = h * velocity;
    let h2a = h2 * acceleration;
    let h3j = h3 * jerk;
    let two = Enclosed::point(2.0);
    let mut controls = [Enclosed::point(0.0); 8];
    let (left, right) = if before {
        controls[..4].copy_from_slice(&[
            p - hv + h2a / 2.0 - h3j / 6.0,
            p - two * hv / 3.0 + h2a / 6.0,
            p - hv / 3.0,
            p,
        ]);
        let outer = [
            controls[0].value,
            (velocity - h * acceleration + h2 * jerk / 2.0).value,
            (acceleration - h * jerk).value,
            node.jerk,
        ];
        (outer, node.jet())
    } else {
        controls[..4].copy_from_slice(&[
            p,
            p + hv / 3.0,
            p + two * hv / 3.0 + h2a / 6.0,
            p + hv + h2a / 2.0 + h3j / 6.0,
        ]);
        let outer = [
            controls[3].value,
            (velocity + h * acceleration + h2 * jerk / 2.0).value,
            (acceleration + h * jerk).value,
            node.jerk,
        ];
        (node.jet(), outer)
    };
    make_piece(
        start,
        end,
        controls,
        3,
        left,
        right,
        coordinate,
        bounds,
        subdivisions,
    )
}

#[allow(clippy::too_many_arguments)]
fn make_piece(
    start: f64,
    end: f64,
    controls: [Enclosed; 8],
    degree: usize,
    left: [f64; 4],
    right: [f64; 4],
    coordinate: SplineCoordinate,
    bounds: &Bounds,
    subdivisions: &mut usize,
) -> Result<BezierPiece, String> {
    let h = end - start;
    if !h.is_finite()
        || h <= 0.0
        || controls[..=degree].iter().any(|value| !value.finite())
        || left.iter().chain(&right).any(|value| !value.is_finite())
    {
        return Err("spline coefficients exceed finite interpolation arithmetic".into());
    }
    let numeric = controls.map(|value| value.value);
    let mut derivative = numeric;
    for order in 0..3 {
        derivative = derivative_controls(derivative, degree - order, h)?;
    }
    certify_bounds(
        controls.map(|value| value.range),
        degree,
        coordinate,
        bounds,
        subdivisions,
    )
    .map_err(|reason| format!("spline span [{start}, {end}]: {reason}"))?;
    Ok(BezierPiece {
        start,
        end,
        degree,
        controls: numeric,
        coordinate_hull: [
            controls[..=degree]
                .iter()
                .map(|x| x.range.lo)
                .fold(f64::INFINITY, f64::min),
            controls[..=degree]
                .iter()
                .map(|x| x.range.hi)
                .fold(f64::NEG_INFINITY, f64::max),
        ],
        left,
        right,
        constant: left[0] == right[0] && zero_derivatives(&left) && zero_derivatives(&right),
    })
}

fn certify_bounds(
    controls: [Interval; 8],
    degree: usize,
    coordinate: SplineCoordinate,
    bounds: &Bounds,
    subdivisions: &mut usize,
) -> Result<(), String> {
    let mut pending = vec![(controls, 0_u8)];
    while let Some((controls, depth)) = pending.pop() {
        let hull = controls[..=degree].iter().fold(
            Interval {
                lo: f64::INFINITY,
                hi: f64::NEG_INFINITY,
            },
            |hull, item| Interval {
                lo: hull.lo.min(item.lo),
                hi: hull.hi.max(item.hi),
            },
        );
        let physical = physical_interval(coordinate, hull);
        if physical.lo >= bounds.min && physical.hi <= bounds.max {
            continue;
        }
        if physical.hi < bounds.min || physical.lo > bounds.max {
            return Err("spline exceeds physical bounds between nodes".into());
        }
        for endpoint in [controls[0], controls[degree]] {
            let physical = physical_interval(coordinate, endpoint);
            if physical.hi < bounds.min || physical.lo > bounds.max {
                return Err("spline exceeds physical bounds between nodes".into());
            }
        }
        if depth == MAX_CERTIFICATE_DEPTH || *subdivisions == 0 {
            return Err("cannot certify spline bounds; reduce derivatives or move the curve away from the bound".into());
        }
        *subdivisions -= 1;
        let (left, right) = subdivide(controls, degree);
        pending.push((right, depth + 1));
        pending.push((left, depth + 1));
    }
    Ok(())
}

fn physical_interval(coordinate: SplineCoordinate, interval: Interval) -> Interval {
    if coordinate != SplineCoordinate::NaturalLog {
        return interval;
    }
    let lower = interval.lo.exp();
    let upper = interval.hi.exp();
    Interval {
        lo: if interval.lo == 0.0 || !lower.is_finite() {
            lower
        } else {
            lower.next_down()
        },
        hi: if interval.hi == 0.0 || !upper.is_finite() {
            upper
        } else {
            upper.next_up()
        },
    }
}

fn subdivide(mut controls: [Interval; 8], degree: usize) -> ([Interval; 8], [Interval; 8]) {
    let mut left = [Interval::point(0.0); 8];
    let mut right = left;
    left[0] = controls[0];
    right[degree] = controls[degree];
    for row in 1..=degree {
        for index in 0..=degree - row {
            controls[index] = controls[index].midpoint(controls[index + 1]);
        }
        left[row] = controls[0];
        right[degree - row] = controls[degree - row];
    }
    (left, right)
}

/// Outward rounding is deliberately local to compilation. It encloses exact
/// arithmetic on the binary64 source data, including rounded control points.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    fn point(value: f64) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }

    fn is_point(self, value: f64) -> bool {
        self.lo == value && self.hi == value
    }

    fn midpoint(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        Self {
            lo: (self.lo * 0.5).next_down() + (other.lo * 0.5).next_down(),
            hi: (self.hi * 0.5).next_up() + (other.hi * 0.5).next_up(),
        }
        .outward()
    }

    fn outward(self) -> Self {
        Self {
            lo: self.lo.next_down(),
            hi: self.hi.next_up(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Enclosed {
    value: f64,
    range: Interval,
}

impl Enclosed {
    fn point(value: f64) -> Self {
        Self {
            value,
            range: Interval::point(value),
        }
    }

    fn finite(self) -> bool {
        self.value.is_finite() && self.range.lo.is_finite() && self.range.hi.is_finite()
    }
}

impl Add for Enclosed {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        if self.range.is_point(0.0) {
            return other;
        }
        if other.range.is_point(0.0) {
            return self;
        }
        Self {
            value: self.value + other.value,
            range: Interval {
                lo: self.range.lo + other.range.lo,
                hi: self.range.hi + other.range.hi,
            }
            .outward(),
        }
    }
}

impl Neg for Enclosed {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            range: Interval {
                lo: -self.range.hi,
                hi: -self.range.lo,
            },
        }
    }
}

impl Sub for Enclosed {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Mul for Enclosed {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        if self.range.is_point(0.0) || other.range.is_point(0.0) {
            return Self::point(0.0);
        }
        if self.range.is_point(1.0) {
            return other;
        }
        if other.range.is_point(1.0) {
            return self;
        }
        let products = [
            self.range.lo * other.range.lo,
            self.range.lo * other.range.hi,
            self.range.hi * other.range.lo,
            self.range.hi * other.range.hi,
        ];
        Self {
            value: self.value * other.value,
            range: Interval {
                lo: products.iter().copied().fold(f64::INFINITY, f64::min),
                hi: products.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            }
            .outward(),
        }
    }
}

impl Div<f64> for Enclosed {
    type Output = Self;
    fn div(self, divisor: f64) -> Self {
        debug_assert!(divisor.is_finite() && divisor > 0.0);
        if self.range.is_point(0.0) || divisor == 1.0 {
            return self;
        }
        Self {
            value: self.value / divisor,
            range: Interval {
                lo: self.range.lo / divisor,
                hi: self.range.hi / divisor,
            }
            .outward(),
        }
    }
}
