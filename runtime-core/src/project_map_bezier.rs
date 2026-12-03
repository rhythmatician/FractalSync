//! Map control-point authoring with automatic, shared C³ endpoint jets.
//!
//! The visible polygon consists of genuine points and times. Geodesic edge
//! vectors, developed into each endpoint tangent frame, supply its cubic-like
//! endpoint derivatives. These have the ordinary cubic Bézier limit for a flat
//! connection. Adjacent polygons reconcile higher derivatives locally; users
//! never author jerk. The runtime interpolant is a Riemannian degree-seven
//! polynomial with a monotone cubic time law. This is an intrinsic
//! control-polygon Hermite construction, not exact geodesic de Casteljau or a
//! minimum-snap variational claim.

use crate::project_bezier::{
    clock_to_parameter, parameter_to_clock, reconcile_derivative, CubicTime,
};
use crate::project_map_path::{
    MapGeometry, MapJets, MapNode, MapPath, MapSegmentDiagnostics, PlanningSensitivitySchedule,
    VERSION_V2,
};
use crate::project_map_spline::{
    coordinate_to_covariant_at, covariant_to_coordinate_at, parallel_transport_jets,
    CompiledIntrinsicPath,
};
use std::collections::BTreeMap;
use std::sync::Arc;

type Point = [f64; 2];
type Matrix = [[f64; 2]; 2];
type CartesianJet = [[f64; 4]; 2];
pub const SOLVER_VERSION: &str = "map-control-polygon-hermite/1";
pub const TIME_METRIC_SOLVER_VERSION: &str = "map-control-polygon-time-metric/1";

fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}
fn scale(a: Point, s: f64) -> Point {
    a.map(|x| x * s)
}
fn norm(a: Point) -> f64 {
    a[0].hypot(a[1])
}
fn apply(m: Matrix, v: Point) -> Point {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}
fn inverse(m: Matrix) -> Result<Matrix, String> {
    let d = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if !d.is_finite() || d == 0.0 {
        return Err("Map control transport is singular".into());
    }
    Ok([[m[1][1] / d, -m[0][1] / d], [-m[1][0] / d, m[0][0] / d]])
}
fn check_geometry(geometry: &MapGeometry) -> Result<(), String> {
    geometry.validate()?;
    if crate::distance_field::distance_field_identity()? != geometry.raster_sha256 {
        return Err("Map path's pinned geometry raster is not the installed raster".into());
    }
    Ok(())
}
pub fn log_map(from: Point, to: Point, geometry: &MapGeometry) -> Result<Point, String> {
    check_geometry(geometry)?;
    geometry.check_planning_point(from)?;
    geometry.check_planning_point(to)?;
    let stamp = crate::distance_field::raster_stamp();
    let value = crate::project_map_path::geodesic_log(from, to, geometry)?;
    if crate::distance_field::raster_generation_since(stamp).is_none() {
        return Err("Map geometry changed during control projection".into());
    }
    Ok(value)
}
pub fn exp_map(from: Point, tangent: Point, geometry: &MapGeometry) -> Result<Point, String> {
    check_geometry(geometry)?;
    if tangent.iter().any(|v| !v.is_finite()) {
        return Err("Map control exponential requires finite values in the provider domain".into());
    }
    geometry.check_planning_point(from)?;
    let stamp = crate::distance_field::raster_stamp();
    let value = crate::project_map_path::geodesic_exp(from, tangent, geometry)?;
    if crate::distance_field::raster_generation_since(stamp).is_none() {
        return Err("Map control exponential left its geometry domain".into());
    }
    geometry.check_planning_point(value)?;
    Ok(value)
}

pub(crate) fn validate_controls(path: &MapPath) -> Result<(), String> {
    if path.nodes.first().is_some_and(|n| n.incoming.is_some())
        || path.nodes.last().is_some_and(|n| n.outgoing.is_some())
    {
        return Err("Outer Map anchors cannot have unused outward controls".into());
    }
    for node in &path.nodes {
        for control in [&node.incoming, &node.outgoing].into_iter().flatten() {
            if !control.time.is_finite() {
                return Err("Map controls require finite times".into());
            }
            path.geometry.check_planning_point(control.c)?;
        }
    }
    for pair in path.nodes.windows(2) {
        let outgoing = pair[0]
            .outgoing
            .as_ref()
            .ok_or("Map span is missing its outgoing control point")?;
        let incoming = pair[1]
            .incoming
            .as_ref()
            .ok_or("Map span is missing its incoming control point")?;
        if !(pair[0].time < outgoing.time
            && outgoing.time <= incoming.time
            && incoming.time < pair[1].time)
        {
            return Err("Map control times must satisfy start < outgoing <= incoming < end".into());
        }
    }
    Ok(())
}

/// Explicit geometry-edit transaction for paired controls. The outgoing
/// handle is the authority at each interior node; its incoming partner is
/// reprojected into the new instantaneous metric with the same time reach.
/// This returns authored data to save/display, never a hidden runtime repair.
/// Ordinary compilation remains strict about incompatible saved handles.
pub fn reproject_coupled_controls(
    path: &MapPath,
    schedule: Option<&PlanningSensitivitySchedule>,
) -> Result<MapPath, String> {
    check_geometry(&path.geometry)?;
    validate_controls(path)?;
    let mut result = path.clone();
    for index in 1..path.nodes.len().saturating_sub(1) {
        let node = &path.nodes[index];
        let incoming = node
            .incoming
            .as_ref()
            .ok_or("missing incoming Map control")?;
        let outgoing = node
            .outgoing
            .as_ref()
            .ok_or("missing outgoing Map control")?;
        let geometry = schedule
            .map(|schedule| schedule.geometry_at(&path.geometry, node.time))
            .transpose()?
            .unwrap_or_else(|| path.geometry.clone());
        let velocity = scale(
            log_map(node.c, outgoing.c, &geometry)?,
            1.0 / (outgoing.time - node.time),
        );
        let incoming_velocity = scale(
            log_map(node.c, incoming.c, &geometry)?,
            1.0 / (incoming.time - node.time),
        );
        let magnitude = norm(velocity).max(norm(incoming_velocity));
        if norm(sub(velocity, incoming_velocity)) <= 5e-8 + 2e-4 * magnitude {
            continue;
        }
        result.nodes[index].incoming.as_mut().unwrap().c = exp_map(
            node.c,
            scale(velocity, incoming.time - node.time),
            &geometry,
        )?;
    }
    Ok(result)
}

fn transport_matrix(from: Point, to: Point, geometry: &MapGeometry) -> Result<Matrix, String> {
    let result = parallel_transport_jets(
        from,
        to,
        MapJets {
            velocity: [1.0, 0.0],
            acceleration: [0.0, 1.0],
            jerk: [0.0; 2],
        },
        geometry,
    )?;
    Ok([
        [result.velocity[0], result.acceleration[0]],
        [result.velocity[1], result.acceleration[1]],
    ])
}

fn to_clock(jets: MapJets, time: [f64; 4]) -> Result<MapJets, String> {
    let coordinates = coordinates_to_clock(
        std::array::from_fn(|axis| {
            [
                0.0,
                jets.velocity[axis],
                jets.acceleration[axis],
                jets.jerk[axis],
            ]
        }),
        time,
    )?;
    Ok(MapJets {
        velocity: coordinates.map(|q| q[1]),
        acceleration: coordinates.map(|q| q[2]),
        jerk: coordinates.map(|q| q[3]),
    })
}
fn from_clock(jets: MapJets, time: [f64; 4]) -> MapJets {
    let coordinates = coordinates_to_parameter(
        std::array::from_fn(|axis| {
            [
                0.0,
                jets.velocity[axis],
                jets.acceleration[axis],
                jets.jerk[axis],
            ]
        }),
        time,
    );
    MapJets {
        velocity: coordinates.map(|q| q[1]),
        acceleration: coordinates.map(|q| q[2]),
        jerk: coordinates.map(|q| q[3]),
    }
}
fn coordinates_to_parameter(jet: CartesianJet, time: [f64; 4]) -> CartesianJet {
    jet.map(|q| clock_to_parameter(q, time))
}
fn coordinates_to_clock(jet: CartesianJet, time: [f64; 4]) -> Result<CartesianJet, String> {
    Ok([
        parameter_to_clock(jet[0], time)?,
        parameter_to_clock(jet[1], time)?,
    ])
}

/// Conservative propagation of a normalized-parameter error bound into the
/// persisted clock. The time law is exact, so only spatial jets contribute.
fn clock_error_bounds(errors: [f64; 3], time: &CubicTime) -> Result<[f64; 3], String> {
    let (minimum, [_, second, third]) = time.derivative_bounds();
    let velocity = errors[0] / minimum;
    let acceleration = (errors[1] + velocity * second) / minimum / minimum;
    let jerk = (errors[2] + velocity * third) / minimum / minimum / minimum
        + 3.0 * acceleration * second / minimum / minimum;
    let result = [velocity, acceleration, jerk];
    if result.iter().any(|v| !v.is_finite()) {
        return Err("Map control clock cannot represent finite numerical derivative bounds".into());
    }
    Ok(result)
}

#[derive(Clone, Debug)]
struct Polygon {
    key: Vec<u64>,
    time: CubicTime,
    left: MapJets,
    right: MapJets,
    constant: bool,
}
fn polygon_key(a: &MapNode, b: &MapNode) -> Vec<u64> {
    let h0 = a.outgoing.as_ref().unwrap();
    let h1 = b.incoming.as_ref().unwrap();
    [a.time, h0.time, h1.time, b.time]
        .into_iter()
        .chain(a.c)
        .chain(h0.c)
        .chain(h1.c)
        .chain(b.c)
        .map(f64::to_bits)
        .collect()
}
fn polygon_fixed(a: &MapNode, b: &MapNode, geometry: &MapGeometry) -> Result<Polygon, String> {
    let h0 = a.outgoing.as_ref().unwrap();
    let h1 = b.incoming.as_ref().unwrap();
    let p = [a.c, h0.c, h1.c, b.c];
    let time = CubicTime::new([a.time, h0.time, h1.time, b.time])?;
    let constant = p.iter().all(|point| *point == p[0]);
    if constant {
        return Ok(Polygon {
            key: polygon_key(a, b),
            time,
            left: MapJets::default(),
            right: MapJets::default(),
            constant,
        });
    }
    let edges = [
        log_map(p[0], p[1], geometry)?,
        log_map(p[1], p[2], geometry)?,
        log_map(p[2], p[3], geometry)?,
    ];
    let m = [
        transport_matrix(p[0], p[1], geometry)?,
        transport_matrix(p[1], p[2], geometry)?,
        transport_matrix(p[2], p[3], geometry)?,
    ];
    let back0 = inverse(m[0])?;
    let back1 = inverse(m[1])?;
    let left = [
        edges[0],
        apply(back0, edges[1]),
        apply(back0, apply(back1, edges[2])),
    ];
    let right = [
        apply(m[2], apply(m[1], apply(m[0], edges[0]))),
        apply(m[2], apply(m[1], edges[1])),
        apply(m[2], edges[2]),
    ];
    let cubic = |e: [Point; 3], end: bool| MapJets {
        velocity: scale(e[if end { 2 } else { 0 }], 3.0),
        acceleration: scale(
            sub(e[if end { 2 } else { 1 }], e[if end { 1 } else { 0 }]),
            6.0,
        ),
        jerk: scale(add(sub(e[2], scale(e[1], 2.0)), e[0]), 6.0),
    };
    Ok(Polygon {
        key: polygon_key(a, b),
        left: to_clock(cubic(left, false), time.jet(0.0))?,
        right: to_clock(cubic(right, true), time.jet(1.0))?,
        time,
        constant,
    })
}

/// Visible endpoint tangents are interpreted in the instantaneous metric at
/// their shared node. Higher endpoint jets use the same control-polygon rule
/// in that tangent space. The actual span then integrates Gamma(c,t), so its
/// interior responds to the complete floor curve, not just endpoint samples.
fn polygon(
    a: &MapNode,
    b: &MapNode,
    geometry: &MapGeometry,
    schedule: Option<&PlanningSensitivitySchedule>,
) -> Result<Polygon, String> {
    let Some(schedule) = schedule else {
        return polygon_fixed(a, b, geometry);
    };
    let left_geometry = schedule.geometry_at(geometry, a.time)?;
    let right_geometry = schedule.geometry_at(geometry, b.time)?;
    let mut result = polygon_fixed(a, b, &left_geometry)?;
    if left_geometry != right_geometry {
        result.right = polygon_fixed(a, b, &right_geometry)?.right;
    }
    Ok(result)
}

fn reconcile(
    left: MapJets,
    right: MapJets,
    left_width: f64,
    right_width: f64,
) -> Result<MapJets, String> {
    let magnitude = norm(left.velocity).max(norm(right.velocity));
    if norm(sub(left.velocity, right.velocity)) > 5e-8 + 2e-4 * magnitude {
        return Err("Map control tangents must be coupled across a shared node".into());
    }
    let blend = |a: Point, b: Point| {
        std::array::from_fn(|axis| reconcile_derivative(a[axis], b[axis], left_width, right_width))
    };
    Ok(MapJets {
        velocity: blend(left.velocity, right.velocity),
        acceleration: blend(left.acceleration, right.acceleration),
        jerk: blend(left.jerk, right.jerk),
    })
}

#[derive(Clone, Debug)]
struct Segment {
    key: Vec<u64>,
    time: CubicTime,
    curve: Arc<CompiledIntrinsicPath>,
}
#[derive(Clone, Debug)]
struct Tail {
    start: f64,
    end: f64,
    curve: Arc<CompiledIntrinsicPath>,
}
#[derive(Clone, Debug)]
pub struct CompiledMapBezier {
    duration: f64,
    geometry: MapGeometry,
    nodes: Vec<MapNode>,
    jets: Vec<MapJets>,
    cartesian: Vec<CartesianJet>,
    polygons: Vec<Polygon>,
    segments: Vec<Segment>,
    tails: Vec<Tail>,
    diagnostics: Vec<MapSegmentDiagnostics>,
    sensitivity_schedule: Option<PlanningSensitivitySchedule>,
}

impl CompiledMapBezier {
    pub fn compile_reusing(
        path: &MapPath,
        duration: f64,
        previous: Option<&Self>,
    ) -> Result<Self, String> {
        Self::compile_reusing_with_sensitivity(path, duration, previous, None)
    }

    pub fn compile_reusing_with_sensitivity(
        path: &MapPath,
        duration: f64,
        previous: Option<&Self>,
        schedule: Option<&PlanningSensitivitySchedule>,
    ) -> Result<Self, String> {
        path.validate_shape(duration)?;
        check_geometry(&path.geometry)?;
        if schedule.is_some() && path.geometry.sensitivity_metric.is_none() {
            return Err("sensitivity schedule requires sensitivity geometry".into());
        }
        let stamp = crate::distance_field::raster_stamp();
        let previous = previous.filter(|old| {
            old.geometry == path.geometry
                && PlanningSensitivitySchedule::same_identity(
                    old.sensitivity_schedule.as_ref(),
                    schedule,
                )
        });
        let old_polygons: BTreeMap<_, _> = previous
            .into_iter()
            .flat_map(|old| old.polygons.iter())
            .map(|p| (p.key.clone(), p))
            .collect();
        let polygons = path
            .nodes
            .windows(2)
            .map(|pair| {
                old_polygons
                    .get(&polygon_key(&pair[0], &pair[1]))
                    .map(|p| Ok((*p).clone()))
                    .unwrap_or_else(|| polygon(&pair[0], &pair[1], &path.geometry, schedule))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut jets = vec![MapJets::default(); path.nodes.len()];
        if !polygons.is_empty() {
            jets[0] = polygons[0].left;
            let last = jets.len() - 1;
            jets[last] = polygons[last - 1].right;
            for i in 1..last {
                jets[i] = reconcile(
                    polygons[i - 1].right,
                    polygons[i].left,
                    path.nodes[i].time - path.nodes[i - 1].time,
                    path.nodes[i + 1].time - path.nodes[i].time,
                )?;
            }
        }
        let cartesian = path
            .nodes
            .iter()
            .zip(&jets)
            .map(|(node, jets)| {
                covariant_to_coordinate_at(node.c, *jets, &path.geometry, schedule, node.time)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let old_segments: BTreeMap<_, _> = previous
            .into_iter()
            .flat_map(|old| old.segments.iter())
            .map(|p| (p.key.clone(), p))
            .collect();
        let mut segments = Vec::with_capacity(polygons.len());
        let mut diagnostics = Vec::new();
        for (i, polygon) in polygons.iter().enumerate() {
            let mut key = polygon.key.clone();
            for jet in [jets[i], jets[i + 1]] {
                key.extend(
                    jet.velocity
                        .into_iter()
                        .chain(jet.acceleration)
                        .chain(jet.jerk)
                        .map(f64::to_bits),
                );
            }
            let reused = old_segments.get(&key);
            let curve = if let Some(old) = reused {
                Arc::clone(&old.curve)
            } else {
                let parameter_jets = [
                    from_clock(jets[i], polygon.time.jet(0.0)),
                    from_clock(jets[i + 1], polygon.time.jet(1.0)),
                ];
                let coordinates = [
                    coordinates_to_parameter(cartesian[i], polygon.time.jet(0.0)),
                    coordinates_to_parameter(cartesian[i + 1], polygon.time.jet(1.0)),
                ];
                let nodes = (0..2)
                    .map(|end| MapNode {
                        id: path.nodes[i + end].id.clone(),
                        time: end as f64,
                        c: path.nodes[i + end].c,
                        jets: Some(parameter_jets[end]),
                        incoming: None,
                        outgoing: None,
                    })
                    .collect();
                let parameter_schedule = schedule
                    .map(|schedule| {
                        let schedule = schedule.clone();
                        let clock = polygon.time.clone();
                        let start = clock.jet(0.0)[0];
                        let end = clock.jet(1.0)[0];
                        let breaks = schedule
                            .breakpoints()
                            .iter()
                            .copied()
                            .filter(|t| *t > start && *t < end)
                            .map(|t| clock.parameter(t))
                            .collect::<Result<Vec<_>, _>>()?;
                        PlanningSensitivitySchedule::new(
                            format!("{};parameter:{key:?}", schedule.identity()),
                            Arc::new(move |parameter| {
                                let time = clock.jet(parameter);
                                let [epsilon, derivative] = schedule.sample(time[0])?;
                                Ok([epsilon, derivative * time[1]])
                            }),
                        )?
                        .with_breakpoints(breaks)
                    })
                    .transpose()?;
                Arc::new(
                    CompiledIntrinsicPath::compile_reusing_with_coordinates_and_sensitivity(
                        &MapPath {
                            version: VERSION_V2.into(),
                            time_coordinate: path.time_coordinate,
                            geometry: path.geometry.clone(),
                            nodes,
                        },
                        1.0,
                        None,
                        Some(&coordinates),
                        parameter_schedule.as_ref(),
                    )?,
                )
            };
            for mut diagnostic in curve.diagnostics().iter().cloned() {
                diagnostic.from_node = path.nodes[i].id.clone();
                diagnostic.to_node = path.nodes[i + 1].id.clone();
                diagnostic.solver_version = if schedule.is_some() {
                    TIME_METRIC_SOLVER_VERSION
                } else {
                    SOLVER_VERSION
                }
                .into();
                diagnostic.reused = reused.is_some();
                for errors in [
                    &mut diagnostic.endpoint_jet_error,
                    &mut diagnostic.step_doubling_jet_error,
                    &mut diagnostic.dense_output_jet_error,
                    &mut diagnostic.jet_tolerance,
                ]
                .into_iter()
                .flatten()
                {
                    *errors = clock_error_bounds(*errors, &polygon.time)?;
                }
                diagnostics.push(diagnostic);
            }
            segments.push(Segment {
                key,
                time: polygon.time.clone(),
                curve,
            });
        }
        let mut tails = Vec::new();
        if path.nodes.len() > 1 {
            let last = path.nodes.len() - 1;
            for (index, start, end, node_time) in [
                (0, 0.0, path.nodes[0].time, path.nodes[0].time),
                (last, path.nodes[last].time, duration, 0.0),
            ] {
                if end <= start {
                    continue;
                }
                let tail_path = MapPath {
                    version: VERSION_V2.into(),
                    time_coordinate: path.time_coordinate,
                    geometry: path.geometry.clone(),
                    nodes: vec![MapNode {
                        id: path.nodes[index].id.clone(),
                        time: node_time,
                        c: path.nodes[index].c,
                        jets: Some(jets[index]),
                        incoming: None,
                        outgoing: None,
                    }],
                };
                let cached = previous
                    .and_then(|old| {
                        old.tails
                            .iter()
                            .find(|tail| tail.start == start && tail.end == end)
                    })
                    .map(|tail| tail.curve.as_ref());
                let tail_schedule = schedule
                    .map(|schedule| {
                        let schedule = schedule.clone();
                        let breaks = schedule
                            .breakpoints()
                            .iter()
                            .map(|time| time - start)
                            .collect();
                        PlanningSensitivitySchedule::new(
                            format!("{};tail:{start:?}:{end:?}", schedule.identity()),
                            Arc::new(move |time| schedule.sample(start + time)),
                        )?
                        .with_breakpoints(breaks)
                    })
                    .transpose()?;
                let curve = Arc::new(CompiledIntrinsicPath::compile_reusing_with_sensitivity(
                    &tail_path,
                    end - start,
                    cached,
                    tail_schedule.as_ref(),
                )?);
                diagnostics.extend(curve.diagnostics().iter().cloned());
                tails.push(Tail { start, end, curve });
            }
        }
        if crate::distance_field::raster_generation_since(stamp).is_none() {
            return Err("Map geometry changed while compiling control points".into());
        }
        Ok(Self {
            duration,
            geometry: path.geometry.clone(),
            nodes: path.nodes.clone(),
            jets,
            cartesian,
            polygons,
            segments,
            tails,
            diagnostics,
            sensitivity_schedule: schedule.cloned(),
        })
    }

    pub fn coordinate_jet(&self, time: f64) -> Result<CartesianJet, String> {
        if !time.is_finite() || time < 0.0 || time > self.duration {
            return Err("Map path evaluation time is outside the project clock duration".into());
        }
        if self.nodes.len() == 1 {
            return Ok(self.cartesian[0]);
        }
        let index = self.nodes.partition_point(|node| node.time < time);
        if self.nodes.get(index).is_some_and(|node| node.time == time) {
            return Ok(self.cartesian[index]);
        }
        if index == 0 || index == self.nodes.len() {
            let tail = self
                .tails
                .iter()
                .find(|tail| time >= tail.start && time <= tail.end)
                .ok_or("missing finite Map continuation")?;
            return tail.curve.coordinate_jet(time - tail.start);
        }
        let segment = &self.segments[index - 1];
        let u = segment.time.parameter(time)?;
        coordinates_to_clock(segment.curve.coordinate_jet(u)?, segment.time.jet(u))
    }
    pub fn covariant_jet(&self, time: f64) -> Result<MapJets, String> {
        if let Some(index) = self.nodes.iter().position(|node| node.time == time) {
            return Ok(self.jets[index]);
        }
        coordinate_to_covariant_at(
            self.coordinate_jet(time)?,
            &self.geometry,
            self.sensitivity_schedule.as_ref(),
            time,
        )
    }
    pub fn maximum_coordinate_speed(&self) -> Result<f64, String> {
        let mut maximum = 0.0_f64;
        for segment in &self.segments {
            let (minimum, _) = segment.time.derivative_bounds();
            if !minimum.is_finite() || minimum <= 0.0 {
                return Err("invalid Map clock speed bound".into());
            }
            maximum = maximum.max(segment.curve.maximum_coordinate_speed()? / minimum);
        }
        for tail in &self.tails {
            maximum = maximum.max(tail.curve.maximum_coordinate_speed()?);
        }
        if !maximum.is_finite() {
            return Err("nonfinite Map Bézier speed bound".into());
        }
        Ok(maximum)
    }
    pub fn coordinate_hulls(&self) -> Vec<[[f64; 2]; 2]> {
        let mut result: Vec<_> = self.nodes.iter().map(|n| n.c.map(|v| [v, v])).collect();
        for segment in &self.segments {
            result.extend(segment.curve.coordinate_hulls());
        }
        for tail in &self.tails {
            result.extend(tail.curve.coordinate_hulls());
        }
        result
    }
    pub fn has_explicit_zero_jet(&self, time: f64) -> bool {
        if !time.is_finite() || time < 0.0 || time > self.duration {
            return false;
        }
        if self.nodes.len() == 1 {
            return true;
        }
        if let Some(i) = self.nodes.iter().position(|n| n.time == time) {
            return self.jets[i].is_zero();
        }
        let i = self.nodes.partition_point(|n| n.time <= time);
        if i == 0 {
            return self.jets[0].is_zero();
        }
        if i == self.nodes.len() {
            return self.jets[i - 1].is_zero();
        }
        self.polygons[i - 1].constant && self.jets[i - 1].is_zero() && self.jets[i].is_zero()
    }
    pub fn diagnostics(&self) -> &[MapSegmentDiagnostics] {
        &self.diagnostics
    }
}
