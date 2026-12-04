//! Free covariant endpoint jets for native Map paths, version 2.
//!
//! A degree-seven Riemannian polynomial satisfies D_t^7 v = 0. We integrate
//! its antidevelopment in a parallel frame E: c'=E P, E'=-Gamma(c')(E),
//! P(s)=sum(r*q_r*s^(r-1),r=1..7). The first three q_r are the prescribed
//! initial covariant jets divided by r!; eight remaining components are solved
//! against endpoint position, velocity, acceleration and jerk. This is not an
//! independently drawn Cartesian Bezier or a minimum-snap variational claim.
//!
//! Numerical convergence and provider validity remain explicit. Shared node
//! Cartesian jets are computed once in the persisted clock and reused at both
//! adjacent polynomial boundaries. The raster connection's directional
//! derivative uses a numerical stencil; the optional conformal sensitivity
//! connection differentiates analytically using its log-gain Hessian.

use crate::choreography_routing::Bounds;
#[cfg(test)]
use crate::manifold_geometry as manifold;
use crate::project_map_path::{
    Connection, ConnectionSample, MapGeometry, MapJets, MapNode, MapPath, MapSegmentDiagnostics,
    PlanningSensitivitySchedule,
};
use crate::project_spline::{
    CompiledSpline, EndpointContinuation, JetNode, Spline, SplineCoordinate,
};
use crate::project_transport::AutomationClock;
use std::collections::BTreeMap;
use std::sync::Arc;

pub const SOLVER_VERSION: &str = "map-riemannian-polynomial/1";
pub const TIME_METRIC_SOLVER_VERSION: &str = "map-riemannian-time-metric/1";
type Vector = [f64; 2];
type Matrix = [[f64; 2]; 2];
type Gamma = [[[f64; 2]; 2]; 2];
type Coefficients = [Vector; 7];
type CartesianJet = [[f64; 4]; 2];
const INITIAL_STEPS: usize = 32;
// A local raster/stencil transition can need one more refinement than a
// smooth-cell path. This increases the finite work budget, never the position
// or derivative tolerance required to accept the compiled curve.
const MAX_STEPS: usize = 1024;
// C³ scalar/audio reconstruction can have a short degree-seven transition.
// Resolve each known reconstruction interval before ordinary step doubling;
// retain a separate finite budget for the resulting nonuniform mesh.
const MIN_SCHEDULE_STEPS: usize = 8;
const MAX_SCHEDULE_CELLS: usize = 131_072;
const MAX_NEWTON: usize = 16;
const ABS_TOL: f64 = 2e-8;
const REL_TOL: f64 = 2e-5;

fn sub(a: Vector, b: Vector) -> Vector {
    [a[0] - b[0], a[1] - b[1]]
}
fn add(a: Vector, b: Vector) -> Vector {
    [a[0] + b[0], a[1] + b[1]]
}
fn scale(a: Vector, s: f64) -> Vector {
    a.map(|x| x * s)
}
fn norm(a: Vector) -> f64 {
    a[0].hypot(a[1])
}
fn multiply(m: Matrix, v: Vector) -> Vector {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}
fn contract(g: Gamma, u: Vector, v: Vector) -> Vector {
    std::array::from_fn(|i| {
        (0..2)
            .flat_map(|j| (0..2).map(move |k| g[i][j][k] * u[j] * v[k]))
            .sum()
    })
}
fn gamma(connection: &mut Connection<'_>, p: Vector) -> Result<Gamma, String> {
    connection.gamma(p)
}

fn gamma_direction(connection: &mut Connection<'_>, p: Vector, v: Vector) -> Result<Gamma, String> {
    let speed = norm(v);
    if speed == 0.0 {
        return Ok([[[0.0; 2]; 2]; 2]);
    }
    let jet = match connection.query(p)? {
        ConnectionSample::Raster(jet) => jet,
        #[cfg(feature = "experimental-sensitivity-atlas")]
        ConnectionSample::Sensitivity(sample) => {
            // D_v Gamma is the same linear conformal expression with H(h)v
            // in place of grad h. No raster stencil or finite differences.
            let derivative = add(
                multiply(sample.log_gain_jet.hessian, v),
                connection.temporal_log_gradient(&sample)?,
            );
            return crate::project_map_path::conformal_christoffel(derivative);
        }
    };
    // A fixed spatial stencil for this provider, independent of adjacent span
    // durations. The estimate is not a certified third-order geometry jet.
    // The connection can vary rapidly within one raster cell. A stencil at
    // one percent of that cell is too broad for third curve derivatives:
    // truncation error is then amplified by the velocity cubed. Keep this
    // node-local spatial stencil small while remaining well above f64 ulps.
    let step = (jet.resolved_scale.max(1e-5) * 0.0001).clamp(1e-8, 1e-6);
    let offset = scale(v, step / speed);
    let plus = gamma(connection, add(p, offset))?;
    let minus = gamma(connection, sub(p, offset))?;
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            std::array::from_fn(|k| (plus[i][j][k] - minus[i][j][k]) * (speed / (2.0 * step)))
        })
    }))
}

pub fn covariant_to_coordinate(
    c: Vector,
    jets: MapJets,
    geometry: &MapGeometry,
) -> Result<CartesianJet, String> {
    covariant_to_coordinate_at(c, jets, geometry, None, 0.0)
}

pub fn covariant_to_coordinate_at(
    c: Vector,
    jets: MapJets,
    geometry: &MapGeometry,
    schedule: Option<&PlanningSensitivitySchedule>,
    time: f64,
) -> Result<CartesianJet, String> {
    ensure_geometry(geometry)?;
    geometry.check_planning_point(c)?;
    covariant_to_coordinate_with(
        c,
        jets,
        &mut Connection::with_schedule(geometry, schedule, time, 1.0),
    )
}

fn covariant_to_coordinate_with(
    c: Vector,
    jets: MapJets,
    connection: &mut Connection<'_>,
) -> Result<CartesianJet, String> {
    if !jets.is_finite() {
        return Err("Map covariant jets must be finite".into());
    }
    if jets.is_zero() {
        return Ok(c.map(|value| [value, 0.0, 0.0, 0.0]));
    }
    let g = gamma(connection, c)?;
    let dg = gamma_direction(connection, c, jets.velocity)?;
    let gv = contract(g, jets.velocity, jets.velocity);
    let a = sub(jets.acceleration, gv);
    let j = sub(
        add(
            sub(
                jets.jerk,
                scale(contract(g, jets.velocity, jets.acceleration), 3.0),
            ),
            scale(contract(g, jets.velocity, gv), 2.0),
        ),
        contract(dg, jets.velocity, jets.velocity),
    );
    let result = std::array::from_fn(|i| [c[i], jets.velocity[i], a[i], j[i]]);
    if result.iter().flatten().any(|x| !x.is_finite()) {
        return Err("Map coordinate jet exceeds finite arithmetic".into());
    }
    Ok(result)
}

pub fn coordinate_to_covariant(
    coordinates: CartesianJet,
    geometry: &MapGeometry,
) -> Result<MapJets, String> {
    coordinate_to_covariant_at(coordinates, geometry, None, 0.0)
}

pub fn coordinate_to_covariant_at(
    coordinates: CartesianJet,
    geometry: &MapGeometry,
    schedule: Option<&PlanningSensitivitySchedule>,
    time: f64,
) -> Result<MapJets, String> {
    if coordinates.iter().flatten().any(|x| !x.is_finite()) {
        return Err("Map Cartesian jets must be finite".into());
    }
    ensure_geometry(geometry)?;
    geometry.check_planning_point(coordinates.map(|a| a[0]))?;
    coordinate_to_covariant_with(
        coordinates,
        &mut Connection::with_schedule(geometry, schedule, time, 1.0),
    )
}

fn coordinate_to_covariant_with(
    coordinates: CartesianJet,
    connection: &mut Connection<'_>,
) -> Result<MapJets, String> {
    let c = coordinates.map(|a| a[0]);
    connection.geometry().check_planning_point(c)?;
    let v = coordinates.map(|a| a[1]);
    let a = coordinates.map(|a| a[2]);
    let j = coordinates.map(|a| a[3]);
    if v == [0.0; 2] && a == [0.0; 2] && j == [0.0; 2] {
        return Ok(MapJets::default());
    }
    let g = gamma(connection, c)?;
    let dg = gamma_direction(connection, c, v)?;
    let cov_a = add(a, contract(g, v, v));
    let cov_j = add(
        sub(
            add(j, scale(contract(g, v, cov_a), 3.0)),
            scale(contract(g, v, contract(g, v, v)), 2.0),
        ),
        contract(dg, v, v),
    );
    let result = MapJets {
        velocity: v,
        acceleration: cov_a,
        jerk: cov_j,
    };
    if !result.is_finite() {
        return Err("Map covariant jet exceeds finite arithmetic".into());
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug)]
struct FrameState {
    /// Exact integration-mesh parameter, including authored reconstruction joins.
    parameter: f64,
    /// Accepted step displacement before adding the accumulated chart offset.
    /// Keeping these low bits matters when dense jerk divides by a small h³.
    local_displacement: Vector,
    /// Integrated displacement. Keep the large absolute chart origin out of
    /// RK additions and dense-control arithmetic, especially for third jets.
    p: Vector,
    origin: Vector,
    e: Matrix,
}
impl FrameState {
    fn initial(p: Vector) -> Self {
        Self {
            parameter: 0.0,
            local_displacement: [0.0; 2],
            p: [0.0; 2],
            origin: p,
            e: [[1.0, 0.0], [0.0, 1.0]],
        }
    }
    fn add(self, other: Self, f: f64) -> Self {
        Self {
            parameter: self.parameter,
            local_displacement: self.local_displacement,
            p: add(self.p, scale(other.p, f)),
            origin: self.origin,
            e: std::array::from_fn(|i| std::array::from_fn(|j| self.e[i][j] + f * other.e[i][j])),
        }
    }
    fn point(self) -> Vector {
        add(self.origin, self.p)
    }
}

fn polynomial(q: &Coefficients, s: f64) -> [Vector; 3] {
    let mut result = [[0.0; 2]; 3];
    for (index, coefficient) in q.iter().enumerate() {
        let r = index + 1;
        for (order, jet) in result.iter_mut().enumerate() {
            if r > order {
                let factor = (0..=order).fold(1.0, |n, k| n * (r - k) as f64)
                    * s.powi((r - order - 1) as i32);
                *jet = add(*jet, scale(*coefficient, factor));
            }
        }
    }
    result
}

fn intrinsic(state: FrameState, q: &Coefficients, s: f64) -> MapJets {
    let [v, a, j] = polynomial(q, s).map(|v| multiply(state.e, v));
    MapJets {
        velocity: v,
        acceleration: a,
        jerk: j,
    }
}

fn integrate_with(
    start: Vector,
    q: &Coefficients,
    grid: &[f64],
    mut connection: impl FnMut(Vector, f64) -> Result<Gamma, String>,
) -> Result<Vec<FrameState>, String> {
    let mut state = FrameState::initial(start);
    let mut states = Vec::with_capacity(grid.len());
    states.push(state);
    let mut derivative = |state: FrameState, s: f64| -> Result<FrameState, String> {
        if state
            .p
            .iter()
            .chain(state.e.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err("Riemannian polynomial integration exceeded finite arithmetic".into());
        }
        let g = connection(state.point(), s)?;
        let velocity = multiply(state.e, polynomial(q, s)[0]);
        let columns: [Vector; 2] = std::array::from_fn(|column| {
            scale(
                contract(g, velocity, [state.e[0][column], state.e[1][column]]),
                -1.0,
            )
        });
        Ok(FrameState {
            parameter: 0.0,
            local_displacement: [0.0; 2],
            p: velocity,
            origin: [0.0; 2],
            e: std::array::from_fn(|i| std::array::from_fn(|j| columns[j][i])),
        })
    };
    // Dormand--Prince fifth-order accepted step (six stages). The embedded
    // fourth-order formula and its seventh FSAL stage are unnecessary here:
    // independent step doubling and dense value/jet checks remain the gate.
    // A fourth-order position integrator gives only O(h^2) dense jerk after
    // its local O(h^5) position defect is divided by a cell width cubed.
    // Reference tableau: Dormand & Prince (1980), also SciPy RK45:
    // https://github.com/scipy/scipy/blob/v1.18.0/scipy/integrate/_ivp/rk.py
    const C: [f64; 6] = [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0];
    const A: [[f64; 5]; 6] = [
        [0.0; 5],
        [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0],
        [
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
            0.0,
        ],
        [
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
        ],
    ];
    const B: [f64; 6] = [
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    ];
    let zero = FrameState {
        parameter: 0.0,
        local_displacement: [0.0; 2],
        p: [0.0; 2],
        origin: [0.0; 2],
        e: [[0.0; 2]; 2],
    };
    for pair in grid.windows(2) {
        let s = pair[0];
        let h = pair[1] - pair[0];
        let mut stages = [zero; 6];
        for i in 0..6 {
            let increment = (0..i).fold(zero, |sum, j| sum.add(stages[j], A[i][j]));
            stages[i] = derivative(state.add(increment, h), s + C[i] * h)?;
        }
        let increment = (0..6).fold(zero, |sum, i| sum.add(stages[i], B[i]));
        state = state.add(increment, h);
        state.parameter = pair[1];
        state.local_displacement = scale(increment.p, h);
        states.push(state);
    }
    Ok(states)
}

fn integrate(
    connection: &mut Connection<'_>,
    start: Vector,
    q: &Coefficients,
    steps: usize,
) -> Result<Vec<FrameState>, String> {
    let breaks = connection.parameter_breakpoints();
    let grid = if breaks.is_empty() {
        (0..=steps)
            .map(|i| i as f64 / steps as f64)
            .collect::<Vec<_>>()
    } else {
        // Split at every authored join, then double every cell at each
        // refinement. Coarse nodes are therefore exactly every other fine
        // node even when reconstruction intervals have unequal durations.
        let breaks: Vec<_> = std::iter::once(0.0)
            .chain(breaks)
            .chain(std::iter::once(1.0))
            .collect();
        let multiplier = steps / INITIAL_STEPS;
        let mut grid = vec![0.0];
        for pair in breaks.windows(2) {
            let width = pair[1] - pair[0];
            let count = ((width * INITIAL_STEPS as f64).ceil() as usize).max(MIN_SCHEDULE_STEPS)
                * multiplier;
            if grid.len() + count > MAX_SCHEDULE_CELLS + 1 {
                return Err("time-dependent Map integration exceeds its work budget; shorten the authored span".into());
            }
            for index in 1..=count {
                let time = if index == count {
                    pair[1]
                } else {
                    pair[0] + width * (index as f64 / count as f64)
                };
                if time <= *grid.last().unwrap() {
                    return Err(
                        "sensitivity reconstruction joins are too close for finite integration"
                            .into(),
                    );
                }
                grid.push(time);
            }
        }
        grid
    };
    integrate_with(start, q, &grid, |p, s| {
        connection.set_parameter(s);
        gamma(connection, p)
    })
}

fn residual(state: FrameState, q: &Coefficients, end: Vector, jets: MapJets) -> [f64; 8] {
    let actual = intrinsic(state, q, 1.0);
    let errors = [
        sub(state.p, sub(end, state.origin)),
        sub(actual.velocity, jets.velocity),
        scale(sub(actual.acceleration, jets.acceleration), 0.5),
        scale(sub(actual.jerk, jets.jerk), 1.0 / 6.0),
    ];
    std::array::from_fn(|i| errors[i / 2][i % 2])
}
fn error_norm(v: &[f64; 8]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn linear_solve<const N: usize>(
    mut matrix: [[f64; N]; N],
    mut rhs: [f64; N],
) -> Result<[f64; N], String> {
    for row in 0..N {
        let scale = matrix[row]
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0, f64::max);
        if !scale.is_finite() || scale == 0.0 {
            return Err("Riemannian polynomial shooting is ill-conditioned".into());
        }
        for item in &mut matrix[row] {
            *item /= scale;
        }
        rhs[row] /= scale;
    }
    for column in 0..N {
        let pivot = (column..N)
            .max_by(|a, b| {
                matrix[*a][column]
                    .abs()
                    .total_cmp(&matrix[*b][column].abs())
            })
            .unwrap();
        if matrix[pivot][column].abs() < 1e-11 {
            return Err(
                "Riemannian polynomial shooting is ill-conditioned; shorten the span or handles"
                    .into(),
            );
        }
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        for row in column + 1..N {
            let factor = matrix[row][column] / matrix[column][column];
            for k in column..N {
                matrix[row][k] -= factor * matrix[column][k];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut result = [0.0; N];
    for row in (0..N).rev() {
        result[row] = (rhs[row]
            - (row + 1..N)
                .map(|k| matrix[row][k] * result[k])
                .sum::<f64>())
            / matrix[row][row];
    }
    if result.iter().any(|x| !x.is_finite()) {
        return Err("Riemannian polynomial shooting correction is nonfinite".into());
    }
    Ok(result)
}

fn flat_guess(
    start: Vector,
    end: Vector,
    initial: MapJets,
    target: MapJets,
) -> Result<Coefficients, String> {
    let mut q = [[0.0; 2]; 7];
    q[0] = initial.velocity;
    q[1] = scale(initial.acceleration, 0.5);
    q[2] = scale(initial.jerk, 1.0 / 6.0);
    for axis in 0..2 {
        let rhs = [
            end[axis] - start[axis] - q[0][axis] - q[1][axis] - q[2][axis],
            target.velocity[axis] - q[0][axis] - 2.0 * q[1][axis] - 3.0 * q[2][axis],
            (target.acceleration[axis] - 2.0 * q[1][axis] - 6.0 * q[2][axis]) / 2.0,
            (target.jerk[axis] - 6.0 * q[2][axis]) / 6.0,
        ];
        let result = linear_solve(
            [
                [1.0, 1.0, 1.0, 1.0],
                [4.0, 5.0, 6.0, 7.0],
                [6.0, 10.0, 15.0, 21.0],
                [4.0, 10.0, 20.0, 35.0],
            ],
            rhs,
        )?;
        for i in 0..4 {
            q[i + 3][axis] = result[i];
        }
    }
    Ok(q)
}

fn shoot(
    connection: &mut Connection<'_>,
    start: Vector,
    end: Vector,
    target: MapJets,
    mut q: Coefficients,
    steps: usize,
    tolerance: f64,
) -> Result<(Coefficients, Vec<FrameState>), String> {
    let mut states = integrate(connection, start, &q, steps)?;
    for _ in 0..MAX_NEWTON {
        let error = residual(*states.last().unwrap(), &q, end, target);
        let magnitude = error_norm(&error);
        if magnitude <= tolerance {
            return Ok((q, states));
        }
        let coefficient_scale = q.iter().map(|v| norm(*v)).fold(1e-5, f64::max);
        let mut jacobian = [[0.0; 8]; 8];
        for column in 0..8 {
            let row = 3 + column / 2;
            let axis = column % 2;
            let delta = 1e-5 * coefficient_scale.max(q[row][axis].abs());
            let mut plus = q;
            plus[row][axis] += delta;
            let mut minus = q;
            minus[row][axis] -= delta;
            let positive = integrate(connection, start, &plus, steps)?;
            let negative = integrate(connection, start, &minus, steps)?;
            let p = residual(*positive.last().unwrap(), &plus, end, target);
            let m = residual(*negative.last().unwrap(), &minus, end, target);
            for i in 0..8 {
                jacobian[i][column] = (p[i] - m[i]) / (2.0 * delta);
            }
        }
        let correction = linear_solve(jacobian, error)?;
        let mut accepted = None;
        for backtrack in 0..12 {
            let factor = 0.5_f64.powi(backtrack);
            let mut candidate = q;
            for i in 0..8 {
                candidate[3 + i / 2][i % 2] -= factor * correction[i];
            }
            if let Ok(trial) = integrate(connection, start, &candidate, steps) {
                if error_norm(&residual(*trial.last().unwrap(), &candidate, end, target))
                    < magnitude
                {
                    accepted = Some((candidate, trial));
                    break;
                }
            }
        }
        let Some((next, next_states)) = accepted else {
            return Err("Riemannian polynomial endpoint solve did not converge; shorten the span or handles".into());
        };
        q = next;
        states = next_states;
    }
    Err("Riemannian polynomial endpoint solve exceeded its iteration budget; shorten the span or handles".into())
}

#[derive(Clone, Debug)]
struct DenseCell {
    start: f64,
    origin: Vector,
    axes: [CompiledSpline; 2],
}

#[derive(Clone, Debug)]
struct CurveData {
    axes: [CompiledSpline; 2],
    origin: Vector,
    /// Time-dependent input knots can require very short dense cells. Those
    /// cells retain each RK step's local displacement, rather than subtracting
    /// already-rounded accumulated positions to recover a small difference.
    /// Static paths keep their original compiled representation/evaluator.
    cells: Vec<DenseCell>,
}

impl CurveData {
    fn relative_jet(&self, time: f64) -> Result<CartesianJet, String> {
        if self.cells.is_empty() {
            return Ok([
                self.axes[0].coordinate_jet_stable(time)?,
                self.axes[1].coordinate_jet_stable(time)?,
            ]);
        }
        let index = self
            .cells
            .partition_point(|cell| cell.start <= time)
            .saturating_sub(1);
        let cell = &self.cells[index];
        let mut jet = [
            cell.axes[0].coordinate_jet_stable(time - cell.start)?,
            cell.axes[1].coordinate_jet_stable(time - cell.start)?,
        ];
        for axis in 0..2 {
            jet[axis][0] += cell.origin[axis];
        }
        Ok(jet)
    }
    fn coordinate_jet(&self, time: f64) -> Result<CartesianJet, String> {
        let mut jet = self.relative_jet(time)?;
        for axis in 0..2 {
            jet[axis][0] += self.origin[axis];
        }
        Ok(jet)
    }
    fn hulls(&self) -> Vec<[[f64; 2]; 2]> {
        if self.cells.is_empty() {
            return absolute_hulls(&self.axes, self.origin);
        }
        self.cells
            .iter()
            .flat_map(|cell| {
                absolute_hulls(&cell.axes, cell.origin)
                    .into_iter()
                    .map(|hull| {
                        std::array::from_fn(|axis| {
                            [
                                (hull[axis][0] + self.origin[axis]).next_down(),
                                (hull[axis][1] + self.origin[axis]).next_up(),
                            ]
                        })
                    })
            })
            .collect()
    }
    fn maximum_speed(&self) -> Result<f64, String> {
        let axes: Vec<_> = if self.cells.is_empty() {
            vec![&self.axes]
        } else {
            self.cells.iter().map(|c| &c.axes).collect()
        };
        let mut maximum = 0.0_f64;
        for axes in axes {
            let x = axes[0].maximum_coordinate_derivatives()?[0];
            let y = axes[1].maximum_coordinate_derivatives()?[0];
            maximum = maximum.max(x.hypot(y));
        }
        Ok(maximum)
    }
}

fn absolute_hulls(axes: &[CompiledSpline; 2], origin: Vector) -> Vec<[[f64; 2]; 2]> {
    axes[0]
        .coordinate_hulls()
        .into_iter()
        .zip(axes[1].coordinate_hulls())
        .map(|(r, i)| {
            std::array::from_fn(|axis| {
                let h = if axis == 0 { r } else { i };
                [
                    (h[0] + origin[axis]).next_down(),
                    (h[1] + origin[axis]).next_up(),
                ]
            })
        })
        .collect()
}
#[derive(Clone, Debug)]
struct Piece {
    start: f64,
    end: f64,
    key: Vec<u64>,
    data: Arc<CurveData>,
    diagnostic: MapSegmentDiagnostics,
}
#[derive(Clone, Debug)]
pub struct CompiledIntrinsicPath {
    duration: f64,
    geometry: MapGeometry,
    nodes: Vec<MapNode>,
    cartesian_nodes: Vec<CartesianJet>,
    pieces: Vec<Piece>,
    diagnostics: Vec<MapSegmentDiagnostics>,
    sensitivity_schedule: Option<PlanningSensitivitySchedule>,
}

fn jet_key(c: Vector, jets: MapJets) -> Vec<u64> {
    c.into_iter()
        .chain(jets.velocity)
        .chain(jets.acceleration)
        .chain(jets.jerk)
        .map(f64::to_bits)
        .collect()
}
fn piece_key(start: &MapNode, end: Option<&MapNode>, width: f64) -> Vec<u64> {
    let mut key = vec![if end.is_some() { 1 } else { 2 }, width.to_bits()];
    key.extend(jet_key(start.c, start.jets.unwrap()));
    if let Some(end) = end {
        key.extend(jet_key(end.c, end.jets.unwrap()));
    }
    key
}

impl CompiledIntrinsicPath {
    pub fn compile_reusing(
        path: &MapPath,
        duration: f64,
        previous: Option<&Self>,
    ) -> Result<Self, String> {
        Self::compile_reusing_with_coordinates_and_sensitivity(path, duration, previous, None, None)
    }

    pub fn compile_reusing_with_sensitivity(
        path: &MapPath,
        duration: f64,
        previous: Option<&Self>,
        schedule: Option<&PlanningSensitivitySchedule>,
    ) -> Result<Self, String> {
        Self::compile_reusing_with_coordinates_and_sensitivity(
            path, duration, previous, None, schedule,
        )
    }

    /// Authoring compilers may supply the same Cartesian endpoint jet after a
    /// nonlinear clock composition, avoiding span-specific rounding of joins.
    pub(crate) fn compile_reusing_with_coordinates_and_sensitivity(
        path: &MapPath,
        duration: f64,
        previous: Option<&Self>,
        coordinates: Option<&[CartesianJet]>,
        schedule: Option<&PlanningSensitivitySchedule>,
    ) -> Result<Self, String> {
        path.validate_shape(duration)?;
        if schedule.is_some() && path.geometry.sensitivity_metric.is_none() {
            return Err("sensitivity schedule requires sensitivity geometry".into());
        }
        let stamp = crate::distance_field::raster_stamp();
        ensure_geometry(&path.geometry)?;
        let previous = previous.filter(|old| {
            old.geometry == path.geometry
                && PlanningSensitivitySchedule::same_identity(
                    old.sensitivity_schedule.as_ref(),
                    schedule,
                )
        });
        let mut cached_nodes = BTreeMap::new();
        let mut cached_pieces = BTreeMap::new();
        if let Some(old) = previous {
            for (node, cart) in old.nodes.iter().zip(&old.cartesian_nodes) {
                let mut key = jet_key(node.c, node.jets.unwrap());
                if schedule.is_some() {
                    key.push(node.time.to_bits());
                }
                cached_nodes.insert(key, *cart);
            }
            for piece in &old.pieces {
                cached_pieces.insert(piece.key.clone(), piece);
            }
        }
        let mut cartesian_nodes = path
            .nodes
            .iter()
            .map(|node| {
                let mut key = jet_key(node.c, node.jets.unwrap());
                if schedule.is_some() {
                    key.push(node.time.to_bits());
                }
                cached_nodes.get(&key).copied().map(Ok).unwrap_or_else(|| {
                    covariant_to_coordinate_at(
                        node.c,
                        node.jets.unwrap(),
                        &path.geometry,
                        schedule,
                        node.time,
                    )
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if let Some(coordinates) = coordinates {
            if coordinates.len() != path.nodes.len()
                || coordinates
                    .iter()
                    .flatten()
                    .flatten()
                    .any(|v| !v.is_finite())
            {
                return Err("invalid shared Map endpoint coordinates".into());
            }
            cartesian_nodes.clone_from_slice(coordinates);
        }
        let mut specifications = Vec::new();
        if path.nodes[0].time > 0.0 {
            specifications.push((0, None, -path.nodes[0].time));
        }
        for index in 0..path.nodes.len() - 1 {
            specifications.push((
                index,
                Some(index + 1),
                path.nodes[index + 1].time - path.nodes[index].time,
            ));
        }
        let last = path.nodes.len() - 1;
        if path.nodes[last].time < duration {
            specifications.push((last, None, duration - path.nodes[last].time));
        }
        let mut pieces = Vec::with_capacity(specifications.len());
        for (index, end_index, width) in specifications {
            let start = &path.nodes[index];
            let end = end_index.map(|i| &path.nodes[i]);
            let mut key = piece_key(start, end, width);
            if schedule.is_some() {
                key.push(start.time.to_bits());
            }
            if coordinates.is_some() {
                key.extend(
                    cartesian_nodes[index]
                        .into_iter()
                        .flatten()
                        .map(f64::to_bits),
                );
                if let Some(end_index) = end_index {
                    key.extend(
                        cartesian_nodes[end_index]
                            .into_iter()
                            .flatten()
                            .map(f64::to_bits),
                    );
                }
            }
            let from_id = if width < 0.0 {
                format!("{}.before", start.id)
            } else {
                start.id.clone()
            };
            let to_id = end.map(|node| node.id.clone()).unwrap_or_else(|| {
                if width < 0.0 {
                    start.id.clone()
                } else {
                    format!("{}.after", start.id)
                }
            });
            let (data, mut diagnostic) = if let Some(cached) = cached_pieces.get(&key) {
                let mut diagnostic = cached.diagnostic.clone();
                diagnostic.reused = true;
                (Arc::clone(&cached.data), diagnostic)
            } else {
                let (data, diagnostic) = solve_piece(
                    start,
                    end,
                    width,
                    cartesian_nodes[index],
                    end_index.map(|i| cartesian_nodes[i]),
                    &path.geometry,
                    schedule,
                )
                .map_err(|e| format!("Map span {from_id} → {to_id}: {e}"))?;
                (Arc::new(data), diagnostic)
            };
            diagnostic.from_node = from_id;
            diagnostic.to_node = to_id;
            pieces.push(Piece {
                start: start.time.min(start.time + width),
                end: start.time.max(start.time + width),
                key,
                data,
                diagnostic,
            });
        }
        pieces.sort_by(|a, b| a.start.total_cmp(&b.start));
        if crate::distance_field::raster_generation_since(stamp).is_none() {
            return Err("Map geometry changed while compiling the path; retry the edit".into());
        }
        let diagnostics = pieces.iter().map(|p| p.diagnostic.clone()).collect();
        Ok(Self {
            duration,
            geometry: path.geometry.clone(),
            nodes: path.nodes.clone(),
            cartesian_nodes,
            pieces,
            diagnostics,
            sensitivity_schedule: schedule.cloned(),
        })
    }

    pub fn coordinate_jet(&self, time: f64) -> Result<CartesianJet, String> {
        if !time.is_finite() || time < 0.0 || time > self.duration {
            return Err("Map path evaluation time is outside the project clock duration".into());
        }
        let node_index = self.nodes.partition_point(|node| node.time < time);
        if self
            .nodes
            .get(node_index)
            .is_some_and(|node| node.time == time)
        {
            return Ok(self.cartesian_nodes[node_index]);
        }
        let index = self
            .pieces
            .partition_point(|piece| piece.start <= time)
            .saturating_sub(1);
        let piece = &self.pieces[index];
        let local = (time - piece.start).clamp(0.0, piece.end - piece.start);
        piece.data.coordinate_jet(local)
    }
    pub fn has_explicit_zero_jet(&self, time: f64) -> bool {
        if !time.is_finite() || time < 0.0 || time > self.duration {
            return false;
        }
        if let Some(node) = self.nodes.iter().find(|node| node.time == time) {
            return node.jets.unwrap().is_zero();
        }
        let first = &self.nodes[0];
        let last = self.nodes.last().unwrap();
        if time < first.time {
            return first.jets.unwrap().is_zero();
        }
        if time > last.time {
            return last.jets.unwrap().is_zero();
        }
        let index = self.nodes.partition_point(|node| node.time <= time);
        self.nodes[index - 1].c == self.nodes[index].c
            && self.nodes[index - 1].jets.unwrap().is_zero()
            && self.nodes[index].jets.unwrap().is_zero()
    }
    /// Global speed estimate of the actual compiled dense polynomials in
    /// their saved clock. This inherits maximum_coordinate_derivatives'
    /// rounded-coefficient evidence, not a formal interval certificate.
    pub fn maximum_coordinate_speed(&self) -> Result<f64, String> {
        let mut maximum = 0.0_f64;
        for piece in &self.pieces {
            maximum = maximum.max(piece.data.maximum_speed()?);
        }
        if !maximum.is_finite() {
            return Err("nonfinite intrinsic Map speed bound".into());
        }
        Ok(maximum)
    }
    pub fn coordinate_hulls(&self) -> Vec<[[f64; 2]; 2]> {
        let mut result: Vec<_> = self
            .nodes
            .iter()
            .map(|node| node.c.map(|x| [x, x]))
            .collect();
        for piece in &self.pieces {
            result.extend(piece.data.hulls());
        }
        result
    }
    pub fn diagnostics(&self) -> &[MapSegmentDiagnostics] {
        &self.diagnostics
    }
}

fn ensure_geometry(geometry: &MapGeometry) -> Result<(), String> {
    geometry.validate()?;
    if crate::distance_field::distance_field_identity()? != geometry.raster_sha256 {
        return Err("Map path's pinned geometry raster is not the installed raster".into());
    }
    Ok(())
}

fn error_between(a: FrameState, b: FrameState, q: &Coefficients, s: f64) -> [f64; 4] {
    let aj = intrinsic(a, q, s);
    let bj = intrinsic(b, q, s);
    [
        norm(sub(a.p, b.p)),
        norm(sub(aj.velocity, bj.velocity)),
        norm(sub(aj.acceleration, bj.acceleration)),
        norm(sub(aj.jerk, bj.jerk)),
    ]
}
fn normalized_error(errors: [f64; 4]) -> f64 {
    errors[0]
        .max(errors[1])
        .max(errors[2] / 2.0)
        .max(errors[3] / 6.0)
}

fn solve_piece(
    start: &MapNode,
    end: Option<&MapNode>,
    width: f64,
    start_cart: CartesianJet,
    end_cart: Option<CartesianJet>,
    geometry: &MapGeometry,
    schedule: Option<&PlanningSensitivitySchedule>,
) -> Result<(CurveData, MapSegmentDiagnostics), String> {
    let initial = start.jets.unwrap().scaled_clock(width);
    let target = end.map(|node| node.jets.unwrap().scaled_clock(width));
    if !initial.is_finite()
        || target.is_some_and(|jets| !jets.is_finite())
        || width == 0.0
        || !width.is_finite()
    {
        return Err("Map normalized endpoint jets exceed finite arithmetic".into());
    }
    let mut q = if let Some(end) = end {
        flat_guess(start.c, end.c, initial, target.unwrap())?
    } else {
        let mut q = [[0.0; 2]; 7];
        q[0] = initial.velocity;
        q[1] = scale(initial.acceleration, 0.5);
        q[2] = scale(initial.jerk, 1.0 / 6.0);
        q
    };
    let scale_value = norm(initial.velocity)
        .max(norm(initial.acceleration) / 2.0)
        .max(norm(initial.jerk) / 6.0)
        .max(end.map(|node| norm(sub(node.c, start.c))).unwrap_or(0.0));
    let tolerance = ABS_TOL.max(REL_TOL * scale_value);
    let jet_tolerance = [
        tolerance / width.abs(),
        2.0 * tolerance / width.powi(2),
        6.0 * tolerance / width.abs().powi(3),
    ];
    if jet_tolerance.iter().any(|x| !x.is_finite()) {
        return Err("Map clock interval is too short for finite derivatives".into());
    }
    let mut diagnostic = MapSegmentDiagnostics {
        from_node: start.id.clone(),
        to_node: end.map(|n| n.id.clone()).unwrap_or_default(),
        solver_version: if schedule.is_some() {
            TIME_METRIC_SOLVER_VERSION
        } else {
            SOLVER_VERSION
        }
        .into(),
        steps: 0,
        endpoint_error: 0.0,
        step_doubling_error: 0.0,
        dense_output_error: 0.0,
        tolerance,
        unresolved_samples: 0,
        provider_version: geometry.planning_provider_version().into(),
        raster_bridge: false,
        reused: false,
        endpoint_jet_error: Some([0.0; 3]),
        step_doubling_jet_error: Some([0.0; 3]),
        jet_tolerance: Some(jet_tolerance),
        dense_output_jet_error: Some([0.0; 3]),
    };
    let mut connection = Connection::with_schedule(geometry, schedule, start.time, width);
    if initial.is_zero() && end.is_none_or(|node| node.c == start.c && node.jets.unwrap().is_zero())
    {
        let mut states = [FrameState::initial(start.c); 2];
        states[1].parameter = 1.0;
        let data = build_dense(&states, &q, width, start_cart, end_cart, &mut connection)?;
        return Ok((data, diagnostic));
    }
    let mut steps = INITIAL_STEPS;
    loop {
        let coarse = if let Some(end) = end {
            let (solved, states) = shoot(
                &mut connection,
                start.c,
                end.c,
                target.unwrap(),
                q,
                steps,
                tolerance * 0.001,
            )?;
            q = solved;
            states
        } else {
            integrate(&mut connection, start.c, &q, steps)?
        };
        let fine = integrate(&mut connection, start.c, &q, steps * 2)?;
        let mut errors = [0.0_f64; 4];
        for (a, b) in coarse.iter().zip(fine.iter().step_by(2)) {
            let current = error_between(*a, *b, &q, a.parameter);
            for i in 0..4 {
                errors[i] = errors[i].max(current[i]);
            }
        }
        if normalized_error(errors) > tolerance {
            steps *= 2;
            if steps > MAX_STEPS / 2 {
                return Err(
                    "Riemannian polynomial integration cannot meet the position/jet tolerance"
                        .into(),
                );
            }
            continue;
        }
        let final_states = if let Some(end) = end {
            let (solved, states) = shoot(
                &mut connection,
                start.c,
                end.c,
                target.unwrap(),
                q,
                steps * 2,
                tolerance * 0.001,
            )?;
            q = solved;
            states
        } else {
            fine
        };
        if let Some(end) = end {
            let residual = residual(*final_states.last().unwrap(), &q, end.c, target.unwrap());
            if error_norm(&residual) > tolerance * 0.001 {
                return Err("Riemannian polynomial endpoint jets did not converge".into());
            }
            diagnostic.endpoint_error = norm([residual[0], residual[1]]);
            diagnostic.endpoint_jet_error = Some([
                norm([residual[2], residual[3]]) / width.abs(),
                2.0 * norm([residual[4], residual[5]]) / width.powi(2),
                6.0 * norm([residual[6], residual[7]]) / width.abs().powi(3),
            ]);
        }
        let reference = integrate(&mut connection, start.c, &q, steps * 4)?;
        // The final Newton solve may change q. Its convergence report must
        // compare two integrations of that final q, not the pre-refinement q.
        let mut errors = [0.0_f64; 4];
        for (a, b) in final_states.iter().zip(reference.iter().step_by(2)) {
            let current = error_between(*a, *b, &q, a.parameter);
            for i in 0..4 {
                errors[i] = errors[i].max(current[i]);
            }
        }
        if normalized_error(errors) > tolerance {
            steps *= 2;
            if steps > MAX_STEPS / 2 {
                return Err(
                    "Riemannian polynomial final position/jet refinement did not converge".into(),
                );
            }
            continue;
        }
        let data = build_dense(
            &final_states,
            &q,
            width,
            start_cart,
            end_cart,
            &mut connection,
        )?;
        let mut dense_error = 0.0_f64;
        let mut dense_jet_error = [0.0_f64; 3];
        for state in &reference {
            let s = state.parameter;
            let time = if width > 0.0 {
                s * width
            } else {
                (1.0 - s) * (-width)
            };
            let mut dense_cart = data.relative_jet(time)?;
            let relative = dense_cart.map(|axis| axis[0]);
            dense_error = dense_error.max(norm(sub(relative, state.p)));
            for axis in 0..2 {
                dense_cart[axis][0] += start.c[axis];
            }
            let p = dense_cart.map(|axis| axis[0]);
            connection.set_parameter(s);
            connection.query(p)?;
            let actual = coordinate_to_covariant_with(dense_cart, &mut connection)?;
            let expected = intrinsic(*state, &q, s).scaled_clock(1.0 / width);
            for (order, (a, b)) in [actual.velocity, actual.acceleration, actual.jerk]
                .into_iter()
                .zip([expected.velocity, expected.acceleration, expected.jerk])
                .enumerate()
            {
                dense_jet_error[order] = dense_jet_error[order].max(norm(sub(a, b)));
            }
        }
        if dense_error > tolerance
            || dense_jet_error
                .iter()
                .zip(jet_tolerance)
                .any(|(e, t)| *e > t)
        {
            steps *= 2;
            if steps > MAX_STEPS / 2 {
                return Err(
                    format!("Riemannian polynomial dense output cannot meet position/jet tolerance (position={dense_error:e}, jets={dense_jet_error:?}, tolerance={jet_tolerance:?})"),
                );
            }
            continue;
        }
        diagnostic.steps = final_states.len() - 1;
        diagnostic.step_doubling_error = errors[0];
        diagnostic.dense_output_error = dense_error;
        diagnostic.dense_output_jet_error = Some(dense_jet_error);
        diagnostic.step_doubling_jet_error = Some([
            errors[1] / width.abs(),
            errors[2] / width.powi(2),
            errors[3] / width.abs().powi(3),
        ]);
        diagnostic.unresolved_samples = connection.unresolved;
        diagnostic.raster_bridge = connection.bridge;
        return Ok((data, diagnostic));
    }
}

fn build_dense(
    states: &[FrameState],
    q: &Coefficients,
    width: f64,
    mut start: CartesianJet,
    mut end: Option<CartesianJet>,
    connection: &mut Connection<'_>,
) -> Result<CurveData, String> {
    let count = states.len() - 1;
    let origin = states[0].origin;
    for axis in 0..2 {
        start[axis][0] -= origin[axis];
    }
    if let Some(end) = &mut end {
        for axis in 0..2 {
            end[axis][0] -= origin[axis];
        }
    }
    let raw = states
        .iter()
        .map(|state| {
            connection.set_parameter(state.parameter);
            let mut cart = covariant_to_coordinate_with(
                state.point(),
                intrinsic(*state, q, state.parameter).scaled_clock(1.0 / width),
                connection,
            )?;
            for axis in 0..2 {
                cart[axis][0] = state.p[axis];
            }
            Ok::<_, String>(cart)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let initial_delta: CartesianJet = std::array::from_fn(|axis| {
        std::array::from_fn(|order| start[axis][order] - raw[0][axis][order])
    });
    let final_delta: CartesianJet = end
        .map(|end| {
            std::array::from_fn(|axis| {
                std::array::from_fn(|order| end[axis][order] - raw[count][axis][order])
            })
        })
        .unwrap_or([[0.0; 4]; 2]);
    let (left_delta, right_delta) = if width > 0.0 {
        (initial_delta, final_delta)
    } else {
        (final_delta, initial_delta)
    };
    // Spread the accepted numerical endpoint residual across the whole span.
    // A final-cell position snap would amplify a tiny position residual into
    // large acceleration/jerk. The global Hermite correction is C³ and its
    // actual position and jet effects are checked against the refined ODE.
    let correction = |axis: usize| {
        CompiledSpline::compile(
            &Spline {
                time_coordinate: AutomationClock::SongSeconds,
                coordinate: SplineCoordinate::Linear,
                continuation: EndpointContinuation::Taylor,
                nodes: vec![
                    JetNode {
                        id: "correction.start".into(),
                        time: 0.0,
                        value: left_delta[axis][0],
                        velocity: left_delta[axis][1],
                        acceleration: left_delta[axis][2],
                        jerk: left_delta[axis][3],
                    },
                    JetNode {
                        id: "correction.end".into(),
                        time: width.abs(),
                        value: right_delta[axis][0],
                        velocity: right_delta[axis][1],
                        acceleration: right_delta[axis][2],
                        jerk: right_delta[axis][3],
                    },
                ],
            },
            &Bounds {
                min: -1e6,
                max: 1e6,
            },
            width.abs(),
        )
    };
    let corrections = [correction(0)?, correction(1)?];
    let mut nodes: [Vec<JetNode>; 2] = [
        Vec::with_capacity(states.len()),
        Vec::with_capacity(states.len()),
    ];
    for (i, original) in raw.iter().enumerate() {
        let s = states[i].parameter;
        let time = if width > 0.0 {
            s * width
        } else {
            (1.0 - s) * (-width)
        };
        let mut cart = *original;
        for axis in 0..2 {
            let delta = corrections[axis].coordinate_jet_stable(time)?;
            for order in 0..4 {
                cart[axis][order] += delta[order];
            }
        }
        if i == 0 {
            cart = start;
        } else if i == count {
            if let Some(end) = end {
                cart = end;
            }
        }
        for axis in 0..2 {
            nodes[axis].push(JetNode {
                id: format!("intrinsic.{i}"),
                time,
                value: cart[axis][0],
                velocity: cart[axis][1],
                acceleration: cart[axis][2],
                jerk: cart[axis][3],
            });
        }
    }
    if width < 0.0 {
        for axis in &mut nodes {
            axis.reverse();
        }
    }
    let compile = |nodes| {
        CompiledSpline::compile(
            &Spline {
                time_coordinate: AutomationClock::SongSeconds,
                coordinate: SplineCoordinate::Linear,
                continuation: EndpointContinuation::Taylor,
                nodes,
            },
            &connection.geometry().polynomial_bounds(4.0),
            width.abs(),
        )
    };
    let mut cells = Vec::new();
    if !connection.parameter_breakpoints().is_empty() {
        for index in 0..count {
            let left_time = nodes[0][index].time;
            let right_time = nodes[0][index + 1].time;
            let cell_width = right_time - left_time;
            let cell_origin = [nodes[0][index].value, nodes[1][index].value];
            let state_index = if width > 0.0 {
                index + 1
            } else {
                count - index
            };
            let orientation = if width > 0.0 { 1.0 } else { -1.0 };
            let make_axis = |axis: usize| {
                let mut left = nodes[axis][index].clone();
                let mut right = nodes[axis][index + 1].clone();
                left.time = 0.0;
                right.time = cell_width;
                left.value = 0.0;
                let correction_delta = corrections[axis].coordinate_jet_stable(right_time)?[0]
                    - corrections[axis].coordinate_jet_stable(left_time)?[0];
                right.value =
                    orientation * states[state_index].local_displacement[axis] + correction_delta;
                CompiledSpline::compile(
                    &Spline {
                        time_coordinate: AutomationClock::SongSeconds,
                        coordinate: SplineCoordinate::Linear,
                        continuation: EndpointContinuation::Taylor,
                        nodes: vec![left, right],
                    },
                    &connection.geometry().polynomial_bounds(4.0),
                    cell_width,
                )
            };
            cells.push(DenseCell {
                start: left_time,
                origin: cell_origin,
                axes: [make_axis(0)?, make_axis(1)?],
            });
        }
    }
    let [real, imag] = nodes;
    let axes = [compile(real)?, compile(imag)?];
    let data = CurveData {
        axes,
        origin,
        cells,
    };
    for hull in data.hulls() {
        connection.geometry().check_planning_hull(hull)?;
    }
    Ok(data)
}

/// Parallel transport all three tangent vectors along the same local Map
/// geodesic used by version 1. Translation is transactional and does not copy
/// chart components unchanged between different tangent spaces.
pub fn parallel_transport_jets(
    from: Vector,
    to: Vector,
    jets: MapJets,
    geometry: &MapGeometry,
) -> Result<MapJets, String> {
    ensure_geometry(geometry)?;
    if !jets.is_finite() || from.iter().chain(&to).any(|x| !x.is_finite()) {
        return Err("Map jet transport requires finite points and jets".into());
    }
    geometry.check_planning_point(from)?;
    geometry.check_planning_point(to)?;
    if from == to || jets.is_zero() {
        return Ok(jets);
    }
    let stamp = crate::distance_field::raster_stamp();
    let start = MapNode {
        id: "transport.start".into(),
        time: 0.0,
        c: from,
        jets: None,
        incoming: None,
        outgoing: None,
    };
    let end = MapNode {
        id: "transport.end".into(),
        time: 1.0,
        c: to,
        jets: None,
        incoming: None,
        outgoing: None,
    };
    let (axes, diagnostic) = crate::project_map_path::solve_segment(&start, &end, geometry)?;
    let mut connection = Connection::new(geometry);
    let integrate_frame =
        |connection: &mut Connection<'_>, steps: usize| -> Result<Matrix, String> {
            let mut frame = [[1.0, 0.0], [0.0, 1.0]];
            let h = 1.0 / steps as f64;
            let mut derivative = |s: f64, e: Matrix| -> Result<Matrix, String> {
                let x = axes[0].coordinate_jet(s.clamp(0.0, 1.0))?;
                let y = axes[1].coordinate_jet(s.clamp(0.0, 1.0))?;
                let g = gamma(connection, [x[0], y[0]])?;
                let columns: [Vector; 2] = std::array::from_fn(|column| {
                    scale(
                        contract(g, [x[1], y[1]], [e[0][column], e[1][column]]),
                        -1.0,
                    )
                });
                Ok(std::array::from_fn(|i| {
                    std::array::from_fn(|j| columns[j][i])
                }))
            };
            let plus = |a: Matrix, b: Matrix, f: f64| {
                std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + f * b[i][j]))
            };
            for index in 0..steps {
                let s = index as f64 / steps as f64;
                let k1 = derivative(s, frame)?;
                let k2 = derivative(s + h / 2.0, plus(frame, k1, h / 2.0))?;
                let k3 = derivative(s + h / 2.0, plus(frame, k2, h / 2.0))?;
                let k4 = derivative(s + h, plus(frame, k3, h))?;
                frame = plus(
                    plus(plus(plus(frame, k1, h / 6.0), k2, h / 3.0), k3, h / 3.0),
                    k4,
                    h / 6.0,
                );
            }
            Ok(frame)
        };
    let mut steps = diagnostic.steps.max(64);
    let result = loop {
        let coarse = integrate_frame(&mut connection, steps)?;
        let fine = integrate_frame(&mut connection, steps * 2)?;
        let error = coarse
            .iter()
            .flatten()
            .zip(fine.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if error <= 2e-6 {
            break MapJets {
                velocity: multiply(fine, jets.velocity),
                acceleration: multiply(fine, jets.acceleration),
                jerk: multiply(fine, jets.jerk),
            };
        }
        steps *= 2;
        if steps > 2048 {
            return Err(
                "Map parallel transport did not converge; move the anchor in smaller steps".into(),
            );
        }
    };
    if !result.is_finite() || crate::distance_field::raster_generation_since(stamp).is_none() {
        return Err("Map parallel transport failed or its geometry changed".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antidevelopment_recovers_degree_seven_hermite_in_flat_connection() {
        let start = [-0.2, 0.1];
        let q = [
            [0.12, -0.03],
            [0.02, 0.01],
            [-0.003, 0.001],
            [0.004, -0.002],
            [-0.005, 0.002],
            [0.003, -0.001],
            [-0.001, 0.0002],
        ];
        let target = q.iter().fold(start, |p, c| add(p, *c));
        let initial = MapJets {
            velocity: q[0],
            acceleration: scale(q[1], 2.0),
            jerk: scale(q[2], 6.0),
        };
        let target_polynomial = polynomial(&q, 1.0);
        let target_jets = MapJets {
            velocity: target_polynomial[0],
            acceleration: target_polynomial[1],
            jerk: target_polynomial[2],
        };
        let reconstructed = flat_guess(start, target, initial, target_jets).unwrap();
        for (a, b) in reconstructed.iter().flatten().zip(q.iter().flatten()) {
            assert!((a - b).abs() < 2e-13);
        }
        let grid: Vec<_> = (0..=32).map(|i| i as f64 / 32.0).collect();
        let states =
            integrate_with(start, &reconstructed, &grid, |_, _| Ok([[[0.0; 2]; 2]; 2])).unwrap();
        assert!(norm(sub(states.last().unwrap().point(), target)) < 1e-12);
        assert!(
            error_norm(&residual(
                *states.last().unwrap(),
                &reconstructed,
                target,
                target_jets
            )) < 1e-10
        );
        assert_eq!(states.last().unwrap().e, [[1.0, 0.0], [0.0, 1.0]]);
    }

    #[test]
    fn zero_endpoint_jets_give_septic_antidevelopment_coefficients() {
        let start = [0.0, 0.0];
        let end = [0.01, -0.02];
        let q = flat_guess(start, end, MapJets::zero(), MapJets::zero()).unwrap();
        for (i, factor) in [35.0, -84.0, 70.0, -20.0].into_iter().enumerate() {
            assert!(norm(sub(q[i + 3], scale(end, factor))) < 1e-12);
        }
        assert_eq!(&q[..3], &[[0.0; 2]; 3]);
        let at_end = polynomial(&q, 1.0);
        assert!(at_end.into_iter().all(|vector| norm(vector) < 1e-12));
    }

    #[test]
    fn covariant_coordinate_roundtrip_preserves_all_three_shared_node_jets() {
        let _guard = crate::distance_field::global_test_mutex().lock().unwrap();
        crate::distance_field::load_builtin_distance_field("mandelbrot_default").unwrap();
        let geometry = MapGeometry::default();
        let c = [-0.745, 0.186];
        let jets = MapJets {
            velocity: [-0.00005, 0.00002],
            acceleration: [0.000001, -0.000002],
            jerk: [0.0000003, 0.0000001],
        };
        let cart = covariant_to_coordinate(c, jets, &geometry).unwrap();
        let recovered = coordinate_to_covariant(cart, &geometry).unwrap();
        for (actual, expected) in [recovered.velocity, recovered.acceleration, recovered.jerk]
            .into_iter()
            .flatten()
            .zip(
                [jets.velocity, jets.acceleration, jets.jerk]
                    .into_iter()
                    .flatten(),
            )
        {
            assert!((actual - expected).abs() < 1e-18);
        }
        assert!(covariant_to_coordinate([f64::NAN, 0.0], MapJets::zero(), &geometry).is_err());
        assert!(coordinate_to_covariant([[0.0, 0.0, 0.0, f64::NAN], [0.0; 4]], &geometry).is_err());
    }

    #[test]
    fn nearby_anchor_transport_preserves_metric_norm_and_returns_consistently() {
        let _guard = crate::distance_field::global_test_mutex().lock().unwrap();
        crate::distance_field::load_builtin_distance_field("mandelbrot_default").unwrap();
        let geometry = MapGeometry::default();
        let from = [-0.745, 0.186];
        let to = [-0.7451, 0.1861];
        let jets = MapJets {
            velocity: [0.00003, -0.00001],
            acceleration: [-0.000004, 0.000002],
            jerk: [0.0000005, 0.0000003],
        };
        let transported = parallel_transport_jets(from, to, jets, &geometry).unwrap();
        let back = parallel_transport_jets(to, from, transported, &geometry).unwrap();
        let start_metric = manifold::induced_metric(
            num_complex::Complex64::new(from[0], from[1]),
            &geometry.manifold(),
        )
        .unwrap();
        let end_metric = manifold::induced_metric(
            num_complex::Complex64::new(to[0], to[1]),
            &geometry.manifold(),
        )
        .unwrap();
        let energy = |v: Vector, g: Matrix| {
            v[0] * (g[0][0] * v[0] + g[0][1] * v[1]) + v[1] * (g[1][0] * v[0] + g[1][1] * v[1])
        };
        for (before, after) in [jets.velocity, jets.acceleration, jets.jerk]
            .into_iter()
            .zip([
                transported.velocity,
                transported.acceleration,
                transported.jerk,
            ])
        {
            let ratio = energy(after, end_metric) / energy(before, start_metric);
            assert!((ratio - 1.0).abs() < 1e-3, "metric energy ratio {ratio}");
        }
        for (a, b) in [jets.velocity, jets.acceleration, jets.jerk]
            .into_iter()
            .zip([back.velocity, back.acceleration, back.jerk])
        {
            assert!(norm(sub(a, b)) < 1e-8 * norm(a).max(1e-5));
        }
    }
}
