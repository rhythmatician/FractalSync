//! Continuous Cartesian motion without a force integrator.
//!
//! `trajectory/1` defines the executed position and its first three time
//! derivatives between observations. A septic Bézier segment is the unique
//! polynomial of degree at most seven matching both endpoint jets. Replanning
//! copies the *evaluated* jet, so the left and right derivatives through order
//! three agree in real arithmetic. Floating-point evaluation has ordinary
//! rounding error; these types do not provide an interval error certificate.
//!
//! The Map metric may score a trajectory or help a planner choose its knots and
//! deadlines. It does not act as a force here. These Cartesian pairs describe
//! one path, not independently retimed Scale/Twist automation lanes. This
//! contract neither bounds derivative magnitudes nor claims smooth pixels.

use serde::{Deserialize, Serialize};

pub const TRAJECTORY_VERSION: &str = "trajectory/1";

type Point = [f64; 2];

/// A Cartesian position and its derivatives with respect to seconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Jet {
    pub position: Point,
    pub velocity: Point,
    pub acceleration: Point,
    pub jerk: Point,
}

impl Jet {
    pub fn at_rest(position: Point) -> Self {
        Self {
            position,
            velocity: [0.0; 2],
            acceleration: [0.0; 2],
            jerk: [0.0; 2],
        }
    }

    pub fn is_finite(&self) -> bool {
        [self.position, self.velocity, self.acceleration, self.jerk]
            .into_iter()
            .flatten()
            .all(f64::is_finite)
    }

    pub fn is_at_rest(&self) -> bool {
        [self.velocity, self.acceleration, self.jerk]
            .into_iter()
            .flatten()
            .all(|x| x == 0.0)
    }
}

/// Endpoint-jet interpolation, evaluated only on its closed time interval.
///
/// Arbitrary finite endpoint jets are supported when the coefficients and
/// their time derivatives remain representable. A nonstationary endpoint is
/// deliberately not extended as a constant hold; the caller must supply the
/// next segment. `TrajectoryScore` and `TrajectoryExecutor` supply that policy.
#[derive(Clone, Debug)]
pub struct SepticSegment {
    start: Jet,
    end: Jet,
    duration: f64,
    /// Each polygon is relative to `start.position`, except derivative rows.
    /// Rows contain position (8), velocity (7), acceleration (6), jerk (5).
    polygons: [[Point; 8]; 4],
}

impl SepticSegment {
    pub fn new(start: Jet, end: Jet, duration: f64) -> Result<Self, &'static str> {
        if !start.is_finite() || !end.is_finite() {
            return Err("trajectory endpoint jet must be finite");
        }
        if !duration.is_finite() || duration <= 0.0 || !(7.0 / duration).is_finite() {
            return Err("trajectory duration must be positive and numerically representable");
        }
        let mut polygons = [[[0.0; 2]; 8]; 4];
        for axis in 0..2 {
            let delta = end.position[axis] - start.position[axis];
            // Multiply in stages: a huge, finite duration must not make
            // at-rest derivatives NaN merely because duration^3 overflows.
            let v0 = start.velocity[axis] * duration;
            let v1 = end.velocity[axis] * duration;
            let a0 = (start.acceleration[axis] * duration) * duration;
            let a1 = (end.acceleration[axis] * duration) * duration;
            let j0 = ((start.jerk[axis] * duration) * duration) * duration;
            let j1 = ((end.jerk[axis] * duration) * duration) * duration;
            polygons[0][0][axis] = 0.0;
            polygons[0][1][axis] = v0 / 7.0;
            polygons[0][2][axis] = 2.0 * (v0 / 7.0) + a0 / 42.0;
            polygons[0][3][axis] = 3.0 * (v0 / 7.0) + a0 / 14.0 + j0 / 210.0;
            polygons[0][4][axis] = delta - 3.0 * (v1 / 7.0) + a1 / 14.0 - j1 / 210.0;
            polygons[0][5][axis] = delta - 2.0 * (v1 / 7.0) + a1 / 42.0;
            polygons[0][6][axis] = delta - v1 / 7.0;
            polygons[0][7][axis] = delta;
        }
        for order in 1..4 {
            let factor = (8 - order) as f64 / duration;
            for i in 0..(8 - order) {
                for axis in 0..2 {
                    polygons[order][i][axis] =
                        (polygons[order - 1][i + 1][axis] - polygons[order - 1][i][axis]) * factor;
                }
            }
        }
        if polygons.iter().flatten().flatten().any(|x| !x.is_finite()) {
            return Err("trajectory coefficients or derivatives are not representable");
        }
        // A convex combination of finite controls stays within their range in
        // exact arithmetic. Check the translated position hull as well.
        if polygons[0]
            .iter()
            .any(|p| (0..2).any(|axis| !(start.position[axis] + p[axis]).is_finite()))
        {
            return Err("trajectory position hull is not representable");
        }
        Ok(Self {
            start,
            end,
            duration,
            polygons,
        })
    }

    /// Nominal control polygon hull in absolute Cartesian coordinates.
    pub fn position_control_bounds(&self) -> [[f64;2];2] {
        let mut bounds = [[f64::INFINITY,f64::NEG_INFINITY];2];
        for p in &self.polygons[0] {
            for a in 0..2 {
                let v=self.start.position[a]+p[a];
                bounds[a][0]=bounds[a][0].min(v);
                bounds[a][1]=bounds[a][1].max(v);
            }
        }
        for a in 0..2 {
            bounds[a][0]=bounds[a][0].min(self.end.position[a]).min(self.start.position[a]);
            bounds[a][1]=bounds[a][1].max(self.end.position[a]).max(self.start.position[a]);
        }
        bounds
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }

    pub fn start(&self) -> Jet {
        self.start
    }

    pub fn end(&self) -> Jet {
        self.end
    }

    pub fn sample(&self, elapsed: f64) -> Result<Jet, &'static str> {
        if !elapsed.is_finite() || elapsed < 0.0 || elapsed > self.duration {
            return Err("segment sample time must lie in its closed interval");
        }
        if elapsed == 0.0 {
            return Ok(self.start);
        }
        if elapsed == self.duration {
            return Ok(self.end);
        }
        let u = elapsed / self.duration;
        let mut value = [[0.0; 2]; 4];
        for (order, output) in value.iter_mut().enumerate() {
            *output = de_casteljau(self.polygons[order], 8 - order, u);
        }
        for axis in 0..2 {
            value[0][axis] += self.start.position[axis];
        }
        let result = Jet {
            position: value[0],
            velocity: value[1],
            acceleration: value[2],
            jerk: value[3],
        };
        if !result.is_finite() {
            return Err("trajectory evaluation is not representable");
        }
        Ok(result)
    }
}

fn de_casteljau(mut controls: [Point; 8], count: usize, u: f64) -> Point {
    for remaining in (1..count).rev() {
        for i in 0..remaining {
            for axis in 0..2 {
                // This convex form avoids overflowing b-a for opposite large
                // finite controls. No extrapolation is accepted by callers.
                controls[i][axis] = (1.0 - u) * controls[i][axis] + u * controls[i + 1][axis];
            }
        }
    }
    controls[0]
}

#[derive(Clone, Debug)]
struct ActiveSegment {
    start_time: f64,
    end_time: f64,
    segment: SepticSegment,
}

/// Causal retargeting authority for a live Cartesian trajectory.
///
/// Initialization is explicitly at rest. Every accepted retarget samples the
/// previous trajectory at that command's time, matches all four jet entries,
/// and arrives at the new target at rest. Silence therefore completes the
/// accepted segment and holds; it does not introduce friction or gravity.
/// Times may repeat, but cannot precede the last observed/commanded time.
/// Rejected commands and observations leave the executor unchanged.
#[derive(Clone, Debug)]
pub struct TrajectoryExecutor {
    time: f64,
    state: Jet,
    active: Option<ActiveSegment>,
}

impl TrajectoryExecutor {
    pub fn new(time: f64, initial: Jet) -> Result<Self, &'static str> {
        if !time.is_finite() || !initial.is_finite() || !initial.is_at_rest() {
            return Err("trajectory initialization requires a finite time and at-rest jet");
        }
        Ok(Self {
            time,
            state: initial,
            active: None,
        })
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn state(&self) -> Jet {
        self.state
    }

    /// Range screen for the accepted segment, or the current stationary hold.
    pub fn position_control_bounds(&self) -> [[f64;2];2] {
        match &self.active {
            Some(active)=>active.segment.position_control_bounds(),
            None=>self.state.position.map(|p|[p,p]),
        }
    }

    pub fn end_time(&self) -> Option<f64> {
        self.active.as_ref().map(|active| active.end_time)
    }

    fn at_time(&self, time: f64) -> Result<Jet, &'static str> {
        if !time.is_finite() || time < self.time {
            return Err("live trajectory time must be finite and nondecreasing");
        }
        match &self.active {
            Some(active) if time < active.end_time => {
                active.segment.sample(time - active.start_time)
            }
            Some(active) => Ok(active.segment.end()),
            None => Ok(self.state),
        }
    }

    pub fn advance(&mut self, time: f64) -> Result<Jet, &'static str> {
        let state = self.at_time(time)?;
        if self
            .active
            .as_ref()
            .is_some_and(|active| time >= active.end_time)
        {
            self.active = None;
        }
        self.time = time;
        self.state = state;
        Ok(state)
    }

    /// Replace only the unexecuted future. The returned jet is the common jet
    /// at the join. The representable deadline is `time + duration`; its actual
    /// span is used consistently when rounding changes the requested duration.
    /// Repeating the current target is still an explicit new command: it
    /// replans from the current jet and replaces the arrival deadline. Callers
    /// that mean "keep executing" should call `advance`, not resend a target.
    pub fn retarget(
        &mut self,
        time: f64,
        target: Point,
        duration: f64,
    ) -> Result<Jet, &'static str> {
        let state = self.at_time(time)?;
        if !duration.is_finite() || duration <= 0.0 {
            return Err("trajectory duration must be positive and finite");
        }
        let end_time = time + duration;
        if !end_time.is_finite() || end_time <= time {
            return Err("trajectory deadline is not representable after its start");
        }
        let segment = SepticSegment::new(state, Jet::at_rest(target), end_time - time)?;
        // Commit only after every validation and coefficient calculation.
        self.time = time;
        self.state = state;
        self.active = Some(ActiveSegment {
            start_time: time,
            end_time,
            segment,
        });
        Ok(state)
    }
}

/// One knot owns the shared jet of its two adjacent score segments.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryKnot {
    pub time: f64,
    pub jet: Jet,
}

/// Random-access continuous score, separate from the causal live executor.
///
/// The first and last knot must be at rest, making the constant extensions
/// outside the authored interval C³. Interior knots may have nonzero jets.
/// Repeated time stamps are refused. Sampling does not mutate this score.
#[derive(Clone, Debug)]
pub struct TrajectoryScore {
    knots: Vec<TrajectoryKnot>,
    segments: Vec<SepticSegment>,
}

impl TrajectoryScore {
    pub fn new(knots: Vec<TrajectoryKnot>) -> Result<Self, &'static str> {
        if knots.is_empty()
            || knots
                .iter()
                .any(|k| !k.time.is_finite() || !k.jet.is_finite())
            || !knots[0].jet.is_at_rest()
            || !knots[knots.len() - 1].jet.is_at_rest()
        {
            return Err("trajectory score requires finite knots and at-rest endpoints");
        }
        let segments = knots
            .windows(2)
            .map(|pair| {
                if pair[1].time <= pair[0].time {
                    return Err("trajectory score knot times must increase strictly");
                }
                SepticSegment::new(pair[0].jet, pair[1].jet, pair[1].time - pair[0].time)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { knots, segments })
    }

    /// Convex-hull coordinate bounds for the stored polynomial controls.
    /// Sufficient range screen in real arithmetic; not an IEEE enclosure.
    pub fn position_control_bounds(&self) -> [[f64; 2]; 2] {
        let mut bounds = [[f64::INFINITY, f64::NEG_INFINITY]; 2];
        for knot in &self.knots {
            for axis in 0..2 {
                bounds[axis][0] = bounds[axis][0].min(knot.jet.position[axis]);
                bounds[axis][1] = bounds[axis][1].max(knot.jet.position[axis]);
            }
        }
        for segment in &self.segments {
            for point in &segment.polygons[0] {
                for axis in 0..2 {
                    let value = segment.start.position[axis] + point[axis];
                    bounds[axis][0] = bounds[axis][0].min(value);
                    bounds[axis][1] = bounds[axis][1].max(value);
                }
            }
        }
        bounds
    }

    pub fn knots(&self) -> &[TrajectoryKnot] {
        &self.knots
    }

    pub fn sample(&self, time: f64) -> Result<Jet, &'static str> {
        if !time.is_finite() {
            return Err("trajectory score sample time must be finite");
        }
        let right = self.knots.partition_point(|knot| knot.time <= time);
        if right == 0 {
            return Ok(self.knots[0].jet);
        }
        if right == self.knots.len() {
            return Ok(self.knots[right - 1].jet);
        }
        self.segments[right - 1].sample(time - self.knots[right - 1].time)
    }
}
