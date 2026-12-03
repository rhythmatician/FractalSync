//! Transactional Map path edits and timeline projections. The host owns
//! pointer capture/history; all coordinate and clock semantics stay in Rust.
use crate::choreography_routing::Authored;
use crate::project::{CompiledProject, Project};
use crate::project_map_bezier::{exp_map, log_map};
use crate::project_map_path::{
    MapControlPoint, MapGeometry, MapJets, MapNode, MapPath, VERSION_V2, VERSION_V3,
};
use crate::project_map_spline::parallel_transport_jets;
use crate::project_registry::{is_seed_projection, MapComponent};
use crate::project_scale_twist;
use crate::project_scale_twist_path::ScaleTwistPath;
use crate::project_transport::{AutomationClock, CompiledTransport};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedEdit {
    pub id: String,
    pub time_seconds: f64,
    pub physical_value: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapDerivative {
    Velocity,
    Acceleration,
    Jerk,
}

impl MapDerivative {
    fn vector(self, jets: MapJets) -> [f64; 2] {
        match self {
            Self::Velocity => jets.velocity,
            Self::Acceleration => jets.acceleration,
            Self::Jerk => jets.jerk,
        }
    }

    fn set(self, jets: &mut MapJets, value: [f64; 2]) {
        match self {
            Self::Velocity => jets.velocity = value,
            Self::Acceleration => jets.acceleration = value,
            Self::Jerk => jets.jerk = value,
        }
    }

    fn factor(self, h: f64) -> f64 {
        match self {
            Self::Velocity => h,
            Self::Acceleration => h * h / 2.0,
            Self::Jerk => h * h * h / 6.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandleSide {
    Incoming,
    Outgoing,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum MapEdit {
    Inspect {
        axis: MapComponent,
    },
    Constant {
        axis: MapComponent,
        value: f64,
        #[serde(default)]
        time_seconds: f64,
    },
    Convert {
        axis: MapComponent,
        id_prefix: String,
        clock: Option<AutomationClock>,
    },
    ConvertHandles {
        axis: MapComponent,
    },
    ConvertCoordinates {
        axis: MapComponent,
    },
    AdoptSensitivity {
        axis: MapComponent,
    },
    Control {
        axis: MapComponent,
        node_id: String,
        side: HandleSide,
        time_seconds: Option<f64>,
        physical_value: Option<f64>,
        c: Option<[f64; 2]>,
    },
    Move {
        axis: MapComponent,
        nodes: Vec<ProjectedEdit>,
    },
    MovePoint {
        axis: MapComponent,
        node_id: String,
        c: [f64; 2],
    },
    Insert {
        axis: MapComponent,
        node_id: String,
        time_seconds: f64,
        physical_value: Option<f64>,
    },
    Delete {
        axis: MapComponent,
        node_ids: Vec<String>,
    },
    Jet {
        axis: MapComponent,
        node_id: String,
        derivative: MapDerivative,
        value: [f64; 2],
    },
    Handle {
        axis: MapComponent,
        node_id: String,
        derivative: MapDerivative,
        side: HandleSide,
        physical_value: Option<f64>,
        c: Option<[f64; 2]>,
    },
    Stop {
        axis: MapComponent,
        node_id: String,
    },
}

impl MapEdit {
    pub fn axis(&self) -> MapComponent {
        match *self {
            Self::Inspect { axis }
            | Self::Constant { axis, .. }
            | Self::Convert { axis, .. }
            | Self::ConvertHandles { axis }
            | Self::ConvertCoordinates { axis }
            | Self::AdoptSensitivity { axis }
            | Self::Control { axis, .. }
            | Self::Move { axis, .. }
            | Self::MovePoint { axis, .. }
            | Self::Insert { axis, .. }
            | Self::Delete { axis, .. }
            | Self::Jet { axis, .. }
            | Self::Handle { axis, .. }
            | Self::Stop { axis, .. } => axis,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ProjectedNode {
    pub id: String,
    pub time: f64,
    pub time_seconds: f64,
    pub c: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale_twist: Option<[f64; 2]>,
    pub physical_value: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jets: Option<MapJets>,
}

/// A display control for a tangent vector, not a point constrained to the
/// authored curve. The signed clock offset supplies a reversible Taylor scale;
/// the host maps these returned coordinates to pixels without geometry math.
#[derive(Clone, Debug, Serialize)]
pub struct ProjectedHandle {
    pub node_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub derivative: Option<MapDerivative>,
    pub side: HandleSide,
    pub time_seconds: f64,
    pub c: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale_twist: Option<[f64; 2]>,
    pub clock_offset: f64,
}

fn spectral_coordinates(
    project: &Project,
    node_id: &str,
    side: Option<HandleSide>,
    c: [f64; 2],
) -> Result<Option<[f64; 2]>, String> {
    let Some(path) = project.instrument.scale_twist_path.as_ref() else {
        return Ok(None);
    };
    let old = path
        .nodes
        .iter()
        .find(|n| n.id == node_id)
        .and_then(|node| match side {
            None => Some(node.scale_twist),
            Some(HandleSide::Incoming) => node.incoming.as_ref().map(|h| h.scale_twist),
            Some(HandleSide::Outgoing) => node.outgoing.as_ref().map(|h| h.scale_twist),
        });
    if let Some(old) = old {
        if project_scale_twist::to_complex(old)? == c {
            return Ok(Some(old));
        }
    }
    // New anchors on a held point have no previous ID. Reuse the saved chart
    // value of that point instead of injecting log/exp roundoff into a constant.
    for node in &path.nodes {
        for w in std::iter::once(node.scale_twist).chain(
            [&node.incoming, &node.outgoing]
                .into_iter()
                .flatten()
                .map(|h| h.scale_twist),
        ) {
            if project_scale_twist::to_complex(w)? == c {
                return Ok(Some(w));
            }
        }
    }
    project_scale_twist::to_coordinates(c).map(Some)
}

fn projected_value(
    c: [f64; 2],
    scale_twist: Option<[f64; 2]>,
    axis: MapComponent,
) -> Result<f64, String> {
    match axis {
        MapComponent::Real | MapComponent::Imag => Ok(c[axis.index()]),
        MapComponent::Scale | MapComponent::Twist => {
            scale_twist.map(|w| w[axis.index()]).ok_or_else(|| {
                "Select Scale/Twist coordinates before editing their projections".into()
            })
        }
    }
}

struct SpectralHint {
    node_id: String,
    side: Option<HandleSide>,
    value: [f64; 2],
}

/// A single-coordinate edit retains the other saved coordinate bit for bit.
/// A no-op bypasses the nonlinear round trip and keeps the same solver point.
fn replace_component(
    project: &Project,
    node_id: &str,
    side: Option<HandleSide>,
    c: [f64; 2],
    axis: MapComponent,
    value: f64,
    hints: &mut Vec<SpectralHint>,
) -> Result<[f64; 2], String> {
    if !value.is_finite() {
        return Err("Map coordinate must be finite".into());
    }
    match axis {
        MapComponent::Real | MapComponent::Imag => {
            let mut point = c;
            point[axis.index()] = value;
            Ok(point)
        }
        MapComponent::Scale | MapComponent::Twist => {
            let mut w = spectral_coordinates(project, node_id, side, c)?
                .ok_or("Select Scale/Twist coordinates before editing their projections")?;
            if value == w[axis.index()] {
                return Ok(c);
            }
            w[axis.index()] = value;
            let point = project_scale_twist::to_complex(w)?;
            hints.push(SpectralHint {
                node_id: node_id.into(),
                side,
                value: w,
            });
            Ok(point)
        }
    }
}

pub fn project_nodes(
    project: &Project,
    transport: &CompiledTransport,
    axis: MapComponent,
) -> Result<Vec<ProjectedNode>, String> {
    let path = project
        .instrument
        .map_path()?
        .ok_or("This project retains legacy Cartesian c authoring")?;
    path.nodes
        .iter()
        .map(|n| {
            let scale_twist = spectral_coordinates(project, &n.id, None, n.c)?;
            Ok(ProjectedNode {
                id: n.id.clone(),
                time: n.time,
                time_seconds: seconds(transport, path.time_coordinate, n.time)?,
                c: n.c,
                scale_twist,
                physical_value: projected_value(n.c, scale_twist, axis)?,
                jets: n.jets,
            })
        })
        .collect()
}

fn handle_offset(path: &MapPath, duration: f64, index: usize, side: HandleSide) -> Option<f64> {
    let node = &path.nodes[index];
    let neighbor = match side {
        HandleSide::Incoming => index
            .checked_sub(1)
            .map(|i| path.nodes[i].time)
            .unwrap_or(0.0),
        HandleSide::Outgoing => path
            .nodes
            .get(index + 1)
            .map(|n| n.time)
            .unwrap_or(duration),
    };
    let h = (neighbor - node.time) / 3.0;
    (h.is_finite() && h != 0.0 && node.time + h != node.time).then_some(h)
}

pub fn project_handles(
    project: &Project,
    transport: &CompiledTransport,
) -> Result<Vec<ProjectedHandle>, String> {
    let path = project
        .instrument
        .map_path()?
        .ok_or("This project retains legacy Cartesian c authoring")?;
    let duration = transport.clock_position(path.time_coordinate, project.duration_seconds)?;
    let mut handles = Vec::with_capacity(path.nodes.len() * 6);
    if path.version == VERSION_V3 {
        for node in &path.nodes {
            for (side, handle) in [
                (HandleSide::Incoming, &node.incoming),
                (HandleSide::Outgoing, &node.outgoing),
            ] {
                if let Some(handle) = handle {
                    handles.push(ProjectedHandle {
                        node_id: node.id.clone(),
                        derivative: None,
                        side,
                        time_seconds: seconds(transport, path.time_coordinate, handle.time)?,
                        c: handle.c,
                        scale_twist: spectral_coordinates(project, &node.id, Some(side), handle.c)?,
                        clock_offset: handle.time - node.time,
                    });
                }
            }
        }
        return Ok(handles);
    }
    for (index, node) in path.nodes.iter().enumerate() {
        for side in [HandleSide::Incoming, HandleSide::Outgoing] {
            let Some(h) = handle_offset(&path, duration, index, side) else {
                continue;
            };
            for derivative in [
                MapDerivative::Velocity,
                MapDerivative::Acceleration,
                MapDerivative::Jerk,
            ] {
                let factor = derivative.factor(h);
                if factor == 0.0 || !factor.is_finite() {
                    continue;
                }
                let vector = derivative.vector(node.jets.unwrap_or_default());
                let c = std::array::from_fn(|i| node.c[i] + factor * vector[i]);
                if c.iter().any(|v| !v.is_finite()) {
                    return Err("Map handle projection exceeds finite precision".into());
                }
                handles.push(ProjectedHandle {
                    node_id: node.id.clone(),
                    derivative: Some(derivative),
                    side,
                    time_seconds: seconds(transport, path.time_coordinate, node.time + h)?,
                    c,
                    scale_twist: None,
                    clock_offset: h,
                });
            }
        }
    }
    Ok(handles)
}

fn clock_factor(
    transport: &CompiledTransport,
    from: AutomationClock,
    to: AutomationClock,
    time: f64,
) -> Result<f64, String> {
    if from == to {
        return Ok(1.0);
    }
    let rate = transport.tempo_at_seconds(time)? / 60.0;
    Ok(match to {
        AutomationClock::SongSeconds => rate,
        AutomationClock::ScoreQuarterNotes => 1.0 / rate,
    })
}

fn sampled_jets(
    compiled: &CompiledProject,
    time_seconds: f64,
    target_clock: AutomationClock,
) -> Result<MapJets, String> {
    let Some(path) = compiled.project().instrument.map_path()? else {
        return Ok(MapJets::default());
    };
    let transport = compiled.transport();
    let old_time = transport.clock_position(path.time_coordinate, time_seconds)?;
    Ok(compiled
        .map_path()
        .ok_or("missing compiled Map path")?
        .covariant_jet(old_time)?
        .scaled_clock(clock_factor(
            transport,
            path.time_coordinate,
            target_clock,
            time_seconds,
        )?))
}

fn seconds(
    transport: &CompiledTransport,
    clock: AutomationClock,
    time: f64,
) -> Result<f64, String> {
    match clock {
        AutomationClock::SongSeconds => Ok(time),
        AutomationClock::ScoreQuarterNotes => transport.quarter_notes_to_seconds(time),
    }
}

fn checked_seconds(project: &Project, time: f64) -> Result<(), String> {
    if !time.is_finite() || time < 0.0 || time > project.duration_seconds {
        Err("Map node time must be within the project duration".into())
    } else {
        Ok(())
    }
}

fn handle_velocity(node: &MapNode, geometry: &MapGeometry) -> Result<[f64; 2], String> {
    if let Some(h) = node.outgoing.as_ref().or(node.incoming.as_ref()) {
        let tangent = log_map(node.c, h.c, geometry)?;
        Ok(tangent.map(|v| v / (h.time - node.time)))
    } else {
        Ok([0.0; 2])
    }
}

/// Handle tangents use the metric at their shared node, even when a handle
/// reaches a different time. Clock conversion keeps retiming edits coherent.
fn effective_geometry(
    compiled: &CompiledProject,
    geometry: &MapGeometry,
    clock: AutomationClock,
    time: f64,
) -> Result<MapGeometry, String> {
    let Some(schedule) = compiled.sensitivity_schedule() else {
        return Ok(geometry.clone());
    };
    let seconds = seconds(compiled.transport(), clock, time)?;
    let clock = compiled
        .project()
        .instrument
        .map_clock()
        .ok_or("missing Map clock")?;
    schedule.geometry_at(
        geometry,
        compiled.transport().clock_position(clock, seconds)?,
    )
}

fn control(
    node: &MapNode,
    time: f64,
    velocity: [f64; 2],
    geometry: &MapGeometry,
) -> Result<MapControlPoint, String> {
    Ok(MapControlPoint {
        time,
        c: exp_map(node.c, velocity.map(|v| v * (time - node.time)), geometry)?,
    })
}

fn default_controls(
    path: &mut MapPath,
    velocities: &[[f64; 2]],
    compiled: &CompiledProject,
) -> Result<(), String> {
    for i in 0..path.nodes.len() {
        let node = &path.nodes[i];
        let geometry =
            effective_geometry(compiled, &path.geometry, path.time_coordinate, node.time)?;
        let incoming = i
            .checked_sub(1)
            .map(|j| {
                control(
                    node,
                    node.time + (path.nodes[j].time - node.time) / 3.0,
                    velocities[i],
                    &geometry,
                )
            })
            .transpose()?;
        let outgoing = path
            .nodes
            .get(i + 1)
            .map(|n| {
                control(
                    node,
                    node.time + (n.time - node.time) / 3.0,
                    velocities[i],
                    &geometry,
                )
            })
            .transpose()?;
        path.nodes[i].incoming = incoming;
        path.nodes[i].outgoing = outgoing;
        path.nodes[i].jets = None;
    }
    Ok(())
}

/// The node and its control tangents move together on the Map surface. This
/// uses parallel transport, not translation of chart-space control points.
fn move_control_node(
    node: &mut MapNode,
    c: [f64; 2],
    time: f64,
    geometry: &MapGeometry,
    target_geometry: &MapGeometry,
) -> Result<(), String> {
    for handle in [&mut node.incoming, &mut node.outgoing]
        .into_iter()
        .flatten()
    {
        if node.c != c || geometry != target_geometry {
            let tangent = log_map(node.c, handle.c, geometry)?;
            let transported = parallel_transport_jets(
                node.c,
                c,
                MapJets {
                    velocity: tangent,
                    ..MapJets::default()
                },
                geometry,
            )?
            .velocity;
            handle.c = exp_map(c, transported, target_geometry)?;
        }
        if time != node.time {
            handle.time += time - node.time;
        }
    }
    if let Some(jets) = node.jets {
        node.jets = Some(parallel_transport_jets(node.c, c, jets, geometry)?);
    }
    node.c = c;
    node.time = time;
    Ok(())
}

fn to_controls(path: &mut MapPath, compiled: &CompiledProject) -> Result<(), String> {
    if path.version == VERSION_V3 {
        return Ok(());
    }
    let velocities = path
        .nodes
        .iter()
        .map(|n| {
            sampled_jets(
                compiled,
                seconds(compiled.transport(), path.time_coordinate, n.time)?,
                path.time_coordinate,
            )
            .map(|j| j.velocity)
        })
        .collect::<Result<Vec<_>, _>>()?;
    path.version = VERSION_V3.into();
    path.geometry.provider_version =
        crate::geometry_provider::AUTHORING_GEOMETRY_PROVIDER_VERSION.into();
    default_controls(path, &velocities, compiled)
}

/// Compatibility editing of the explicit-jet representation is intentional.
/// Converting a control polygon copies its compiled node jets; it never runs
/// on load and is not part of the normal handle UI.
fn to_jets(path: &mut MapPath, compiled: &CompiledProject) -> Result<(), String> {
    if path.version != VERSION_V3 {
        *path = path.convert_to_free_jets()?;
        return Ok(());
    }
    for node in &mut path.nodes {
        node.jets = Some(sampled_jets(
            compiled,
            seconds(compiled.transport(), path.time_coordinate, node.time)?,
            path.time_coordinate,
        )?);
        node.incoming = None;
        node.outgoing = None;
    }
    path.version = VERSION_V2.into();
    Ok(())
}

/// No installed document is mutated. The returned candidate has passed the
/// same path solver, clock and branch certificates as playback/export.
pub fn edit(compiled: &CompiledProject, action: &MapEdit) -> Result<CompiledProject, String> {
    let axis = action.axis();
    let mut project = compiled.project().clone();
    if matches!(action, MapEdit::AdoptSensitivity { .. }) {
        if project.has_shore_permeability() {
            return Ok(compiled.clone());
        }
        let mut path = project.instrument.map_path()?.ok_or(
            "Convert legacy Cartesian c to an intrinsic Map path before adopting sensitivity choreography",
        )?;
        if !project.instrument.is_scale_twist()
            && project
                .routing
                .routes
                .iter()
                .any(|route| matches!(route.parameter_id.as_str(), "julia.scale" | "julia.turn"))
        {
            return Err("Legacy Scale/Turn routes use different units. Remove or re-author them before adopting Scale/Twist sensitivity choreography".into());
        }
        to_controls(&mut path, compiled)?;
        let metric = path
            .geometry
            .sensitivity_metric
            .clone()
            .unwrap_or_else(crate::project_permeability::default_metric);
        let mut permeability = crate::project_registry::shore_permeability_descriptor().parameter();
        if metric.epsilon < permeability.bounds.min || metric.epsilon > permeability.bounds.max {
            return Err("The saved sensitivity floor is outside the supported Shore permeability range [0.001, 100]; choose a supported floor before adoption".into());
        }
        permeability.authored = Authored::Constant {
            value: metric.epsilon,
        };
        path.geometry.sensitivity_metric = Some(metric);
        project.instrument.scale_twist_path = Some(ScaleTwistPath::from_map_path_preserving(
            &path,
            project.instrument.scale_twist_path.as_ref(),
        )?);
        project.instrument.c_path = None;
        project.routing.parameters.push(permeability);
        return CompiledProject::compile_reusing(project, Some(compiled));
    }
    if matches!(action, MapEdit::ConvertCoordinates { .. }) {
        if project.instrument.is_scale_twist() {
            return Ok(compiled.clone());
        }
        let path = project.instrument.c_path.as_ref().ok_or(
            "Convert legacy Cartesian c to an intrinsic Map path before choosing Scale/Twist coordinates",
        )?;
        if path.version != VERSION_V3 {
            return Err("Select Bézier handles before choosing Scale/Twist coordinates".into());
        }
        if project
            .routing
            .routes
            .iter()
            .any(|r| matches!(r.parameter_id.as_str(), "julia.scale" | "julia.turn"))
        {
            return Err("This project has legacy Scale/Turn routes with complex-coordinate depths. Retain this project or explicitly remove those routes before choosing Scale/Twist coordinates; their units cannot be silently reinterpreted".into());
        }
        project.instrument.scale_twist_path = Some(ScaleTwistPath::from_map_path(path)?);
        project.instrument.c_path = None;
        return CompiledProject::compile_reusing(project, Some(compiled));
    }
    if project.instrument.is_scale_twist()
        && matches!(
            action,
            MapEdit::Jet { .. } | MapEdit::Handle { .. } | MapEdit::Stop { .. }
        )
    {
        return Err("Scale/Twist authoring uses intrinsic control points; explicit Cartesian derivative editing is retained only for legacy paths".into());
    }
    if !project.instrument.is_scale_twist()
        && matches!(axis, MapComponent::Scale | MapComponent::Twist)
    {
        return Err("Select Scale/Twist coordinates before editing their projections".into());
    }
    if !project.instrument.is_surface() {
        if !matches!(action, MapEdit::Convert { .. }) {
            return Err("Convert the legacy Cartesian c to a Map Surface path before editing its shared nodes".into());
        }
        if project
            .routing
            .routes
            .iter()
            .any(|r| is_seed_projection(&r.parameter_id))
        {
            return Err("Legacy c has Cartesian routes. Retain this project or explicitly remove those routes before converting; they cannot be silently reinterpreted as Scale/Turn".into());
        }
        let mut c = [0.0; 2];
        for (i, id) in ["julia.seed_real", "julia.seed_imag"].iter().enumerate() {
            let parameter = project
                .routing
                .parameters
                .iter()
                .find(|p| p.id == *id)
                .ok_or("missing legacy c component")?;
            let Authored::Constant { value } = parameter.authored else {
                return Err("Legacy c contains a Cartesian curve. An intrinsic replacement would change that trajectory; automatic conversion is unavailable".into());
            };
            c[i] = value;
        }
        project
            .routing
            .parameters
            .retain(|p| !is_seed_projection(&p.id));
        project.instrument.c_path = Some(MapPath::constant_bezier(c));
    }
    let duration_seconds = project.duration_seconds;
    let transport = compiled.transport();
    let mut owned_path = project
        .instrument
        .map_path()?
        .expect("path established above");
    let path = &mut owned_path;
    let mut hints = Vec::new();
    match action {
        MapEdit::Inspect { .. } => return Ok(compiled.clone()),
        MapEdit::ConvertCoordinates { .. } => unreachable!("coordinate conversion returned above"),
        MapEdit::AdoptSensitivity { .. } => unreachable!("sensitivity adoption returned above"),
        MapEdit::Constant {
            value,
            time_seconds,
            ..
        } => {
            checked_seconds(compiled.project(), *time_seconds)?;
            if !value.is_finite() {
                return Err("Map coordinate must be finite".into());
            }
            let id = path
                .nodes
                .first()
                .ok_or("Map path has no nodes")?
                .id
                .clone();
            let c = replace_component(
                &project,
                &id,
                None,
                compiled.authored_c(*time_seconds)?,
                axis,
                *value,
                &mut hints,
            )?;
            path.nodes = vec![MapNode {
                id,
                time: 0.0,
                c,
                jets: (path.version == VERSION_V2).then(MapJets::default),
                incoming: None,
                outgoing: None,
            }];
        }
        MapEdit::Convert {
            id_prefix, clock, ..
        } => {
            if id_prefix.trim().is_empty() {
                return Err("Map node ID prefix must be nonempty".into());
            }
            if let Some(clock) = clock {
                if *clock != path.time_coordinate {
                    for node in &mut path.nodes {
                        let t = seconds(transport, path.time_coordinate, node.time)?;
                        for handle in [&mut node.incoming, &mut node.outgoing]
                            .into_iter()
                            .flatten()
                        {
                            let ht = seconds(transport, path.time_coordinate, handle.time)?;
                            handle.time = transport.clock_position(*clock, ht)?;
                        }
                        if let Some(jets) = &mut node.jets {
                            *jets = jets.scaled_clock(clock_factor(
                                transport,
                                path.time_coordinate,
                                *clock,
                                t,
                            )?);
                        }
                        node.time = transport.clock_position(*clock, t)?;
                    }
                    path.time_coordinate = *clock;
                }
            }
            if path.nodes.len() == 1 {
                let first = &mut path.nodes[0];
                first.time = 0.0;
                first.c = compiled.authored_c(0.0)?;
                first.jets = if path.version == VERSION_V2 {
                    Some(sampled_jets(compiled, 0.0, path.time_coordinate)?)
                } else {
                    None
                };
                let c = compiled.authored_c(duration_seconds)?;
                let jets = if path.version == VERSION_V2 {
                    Some(sampled_jets(
                        compiled,
                        duration_seconds,
                        path.time_coordinate,
                    )?)
                } else {
                    None
                };
                path.nodes.push(MapNode {
                    id: format!("{id_prefix}.end"),
                    time: transport.clock_position(path.time_coordinate, duration_seconds)?,
                    c,
                    jets,
                    incoming: None,
                    outgoing: None,
                });
                if path.version == VERSION_V3 {
                    default_controls(path, &[[0.0; 2]; 2], compiled)?;
                }
            }
        }
        MapEdit::ConvertHandles { .. } => to_controls(path, compiled)?,
        MapEdit::Control {
            node_id,
            side,
            time_seconds,
            physical_value,
            c,
            ..
        } => {
            if path.version != VERSION_V3 {
                return Err("Select Bézier handles to convert this Map path before editing its control points".into());
            }
            if physical_value.is_some() == c.is_some() {
                return Err(
                    "A Map control edit requires exactly one projected value or complex point"
                        .into(),
                );
            }
            if let Some(time) = time_seconds {
                checked_seconds(compiled.project(), *time)?;
            }
            let node = path
                .nodes
                .iter_mut()
                .find(|n| n.id == *node_id)
                .ok_or("unknown Map node ID")?;
            let (selected, opposite) = match side {
                HandleSide::Incoming => (&mut node.incoming, &mut node.outgoing),
                HandleSide::Outgoing => (&mut node.outgoing, &mut node.incoming),
            };
            let selected = selected
                .as_mut()
                .ok_or("No Map control exists on this side of the node")?;
            let original = selected.clone();
            if let Some(time) = time_seconds {
                if *time != seconds(transport, path.time_coordinate, selected.time)? {
                    selected.time = transport.clock_position(path.time_coordinate, *time)?;
                }
            }
            if selected.time == node.time {
                return Err("A timeline handle needs a nonzero time reach".into());
            }
            if let Some(c) = c {
                selected.c = *c;
            }
            if let Some(value) = physical_value {
                selected.c = replace_component(
                    &project,
                    node_id,
                    Some(*side),
                    selected.c,
                    axis,
                    *value,
                    &mut hints,
                )?;
            }
            if *selected != original {
                let geometry =
                    effective_geometry(compiled, &path.geometry, path.time_coordinate, node.time)?;
                let tangent = log_map(node.c, selected.c, &geometry)?;
                if let Some(other) = opposite {
                    let factor = (other.time - node.time) / (selected.time - node.time);
                    other.c = exp_map(node.c, tangent.map(|v| v * factor), &geometry)?;
                }
            }
        }
        MapEdit::Move { nodes, .. } => {
            let mut ids = BTreeSet::new();
            for change in nodes {
                if !ids.insert(&change.id) {
                    return Err("duplicate Map node edit".into());
                }
                checked_seconds(compiled.project(), change.time_seconds)?;
                if !change.physical_value.is_finite() {
                    return Err("Map coordinate must be finite".into());
                }
                let node = path
                    .nodes
                    .iter_mut()
                    .find(|n| n.id == change.id)
                    .ok_or("unknown Map node ID")?;
                let c = replace_component(
                    &project,
                    &change.id,
                    None,
                    node.c,
                    axis,
                    change.physical_value,
                    &mut hints,
                )?;
                let time = if change.time_seconds
                    == seconds(transport, path.time_coordinate, node.time)?
                {
                    node.time
                } else {
                    transport.clock_position(path.time_coordinate, change.time_seconds)?
                };
                let geometry =
                    effective_geometry(compiled, &path.geometry, path.time_coordinate, node.time)?;
                let target =
                    effective_geometry(compiled, &path.geometry, path.time_coordinate, time)?;
                move_control_node(node, c, time, &geometry, &target)?;
            }
            if path.version != VERSION_V3 {
                path.nodes.sort_by(|a, b| a.time.total_cmp(&b.time));
            }
        }
        MapEdit::MovePoint { node_id, c, .. } => {
            if c.iter().any(|v| !v.is_finite()) {
                return Err("Map coordinates must be finite".into());
            }
            let node = path
                .nodes
                .iter_mut()
                .find(|n| n.id == *node_id)
                .ok_or("unknown Map node ID")?;
            let geometry =
                effective_geometry(compiled, &path.geometry, path.time_coordinate, node.time)?;
            move_control_node(node, *c, node.time, &geometry, &geometry)?;
        }
        MapEdit::Insert {
            node_id,
            time_seconds,
            physical_value,
            ..
        } => {
            checked_seconds(compiled.project(), *time_seconds)?;
            let time = transport.clock_position(path.time_coordinate, *time_seconds)?;
            if path
                .nodes
                .iter()
                .any(|n| n.id == *node_id || n.time == time)
            {
                return Err("A Map node already has this ID or time".into());
            }
            let velocities = if path.version == VERSION_V3 {
                path.nodes
                    .iter()
                    .map(|n| {
                        Ok((
                            n.id.clone(),
                            handle_velocity(
                                n,
                                &effective_geometry(
                                    compiled,
                                    &path.geometry,
                                    path.time_coordinate,
                                    n.time,
                                )?,
                            )?,
                        ))
                    })
                    .collect::<Result<BTreeMap<_, _>, String>>()?
            } else {
                BTreeMap::new()
            };
            let anchor = compiled.authored_c(*time_seconds)?;
            let mut c = anchor;
            if let Some(value) = physical_value {
                if !value.is_finite() {
                    return Err("Map coordinate must be finite".into());
                }
                c = replace_component(&project, node_id, None, c, axis, *value, &mut hints)?;
            }
            path.nodes.push(MapNode {
                id: node_id.clone(),
                time: transport.clock_position(path.time_coordinate, *time_seconds)?,
                c,
                jets: if path.version == VERSION_V2 {
                    let time = transport.clock_position(path.time_coordinate, *time_seconds)?;
                    let jets = compiled
                        .map_path()
                        .ok_or("missing compiled Map path")?
                        .covariant_jet(time)?;
                    Some(parallel_transport_jets(
                        anchor,
                        c,
                        jets,
                        &effective_geometry(compiled, &path.geometry, path.time_coordinate, time)?,
                    )?)
                } else {
                    None
                },
                incoming: None,
                outgoing: None,
            });
            path.nodes.sort_by(|a, b| a.time.total_cmp(&b.time));
            if path.version == VERSION_V3 {
                let jets = sampled_jets(compiled, *time_seconds, path.time_coordinate)?;
                let velocity = parallel_transport_jets(
                    anchor,
                    c,
                    jets,
                    &effective_geometry(compiled, &path.geometry, path.time_coordinate, time)?,
                )?
                .velocity;
                let i = path.nodes.iter().position(|n| n.id == *node_id).unwrap();
                if i > 0 {
                    let h = (time - path.nodes[i - 1].time) / 3.0;
                    let left = &mut path.nodes[i - 1];
                    left.outgoing = Some(control(
                        left,
                        left.time + h,
                        velocities[&left.id],
                        &effective_geometry(
                            compiled,
                            &path.geometry,
                            path.time_coordinate,
                            left.time,
                        )?,
                    )?);
                    path.nodes[i].incoming = Some(control(
                        &path.nodes[i],
                        time - h,
                        velocity,
                        &effective_geometry(compiled, &path.geometry, path.time_coordinate, time)?,
                    )?);
                }
                if i + 1 < path.nodes.len() {
                    let h = (path.nodes[i + 1].time - time) / 3.0;
                    let right = &mut path.nodes[i + 1];
                    right.incoming = Some(control(
                        right,
                        right.time - h,
                        velocities[&right.id],
                        &effective_geometry(
                            compiled,
                            &path.geometry,
                            path.time_coordinate,
                            right.time,
                        )?,
                    )?);
                    path.nodes[i].outgoing = Some(control(
                        &path.nodes[i],
                        time + h,
                        velocity,
                        &effective_geometry(compiled, &path.geometry, path.time_coordinate, time)?,
                    )?);
                }
            }
        }
        MapEdit::Delete { node_ids, .. } => {
            let ids: BTreeSet<_> = node_ids.iter().collect();
            if ids.len() != node_ids.len()
                || ids
                    .iter()
                    .any(|id| !path.nodes.iter().any(|n| &n.id == *id))
            {
                return Err("invalid Map node deletion".into());
            }
            let old_edges: BTreeSet<_> = path
                .nodes
                .windows(2)
                .map(|p| (p[0].id.clone(), p[1].id.clone()))
                .collect();
            let velocities = if path.version == VERSION_V3 {
                path.nodes
                    .iter()
                    .map(|n| {
                        Ok((
                            n.id.clone(),
                            handle_velocity(
                                n,
                                &effective_geometry(
                                    compiled,
                                    &path.geometry,
                                    path.time_coordinate,
                                    n.time,
                                )?,
                            )?,
                        ))
                    })
                    .collect::<Result<BTreeMap<_, _>, String>>()?
            } else {
                BTreeMap::new()
            };
            path.nodes.retain(|n| !ids.contains(&n.id));
            if path.nodes.is_empty() {
                return Err("A Map path must retain at least one node".into());
            }
            if path.version == VERSION_V3 {
                path.nodes.first_mut().unwrap().incoming = None;
                path.nodes.last_mut().unwrap().outgoing = None;
                for i in 0..path.nodes.len().saturating_sub(1) {
                    if old_edges.contains(&(path.nodes[i].id.clone(), path.nodes[i + 1].id.clone()))
                    {
                        continue;
                    }
                    let h = (path.nodes[i + 1].time - path.nodes[i].time) / 3.0;
                    let left = &mut path.nodes[i];
                    left.outgoing = Some(control(
                        left,
                        left.time + h,
                        velocities[&left.id],
                        &effective_geometry(
                            compiled,
                            &path.geometry,
                            path.time_coordinate,
                            left.time,
                        )?,
                    )?);
                    let right = &mut path.nodes[i + 1];
                    right.incoming = Some(control(
                        right,
                        right.time - h,
                        velocities[&right.id],
                        &effective_geometry(
                            compiled,
                            &path.geometry,
                            path.time_coordinate,
                            right.time,
                        )?,
                    )?);
                }
            }
        }
        MapEdit::Jet {
            node_id,
            derivative,
            value,
            ..
        } => {
            if value.iter().any(|v| !v.is_finite()) {
                return Err("Map derivatives must be finite".into());
            }
            to_jets(path, compiled)?;
            let node = path
                .nodes
                .iter_mut()
                .find(|n| n.id == *node_id)
                .ok_or("unknown Map node ID")?;
            derivative.set(node.jets.as_mut().expect("converted jets"), *value);
        }
        MapEdit::Handle {
            node_id,
            derivative,
            side,
            physical_value,
            c,
            ..
        } => {
            if physical_value.is_some() == c.is_some() {
                return Err(
                    "A Map handle edit requires exactly one projected value or complex endpoint"
                        .into(),
                );
            }
            let index = path
                .nodes
                .iter()
                .position(|n| n.id == *node_id)
                .ok_or("unknown Map node ID")?;
            let duration = transport.clock_position(path.time_coordinate, duration_seconds)?;
            let h = handle_offset(path, duration, index, *side)
                .ok_or("No Map handle exists on that side of this node")?;
            let factor = derivative.factor(h);
            if factor == 0.0 || !factor.is_finite() {
                return Err(
                    "Map handle scale exceeds finite precision; edit the derivative numerically"
                        .into(),
                );
            }
            // A compatibility edit from /3 begins with its actual compiled
            // vectors, so editing one projection preserves the other axis.
            to_jets(path, compiled)?;
            let node = &path.nodes[index];
            let mut vector = derivative.vector(node.jets.unwrap_or_default());
            if let Some(value) = physical_value {
                vector[axis.index()] = (value - node.c[axis.index()]) / factor;
            }
            if let Some(c) = c {
                vector = std::array::from_fn(|i| (c[i] - node.c[i]) / factor);
            }
            if vector.iter().any(|v| !v.is_finite()) {
                return Err("Map derivatives must be finite".into());
            }
            derivative.set(
                path.nodes[index].jets.as_mut().expect("converted jets"),
                vector,
            );
        }
        MapEdit::Stop { node_id, .. } => {
            to_jets(path, compiled)?;
            let node = path
                .nodes
                .iter_mut()
                .find(|n| n.id == *node_id)
                .ok_or("unknown Map node ID")?;
            node.jets = Some(MapJets::default());
        }
    }
    if let Some(previous) = project.instrument.scale_twist_path.as_ref() {
        project.instrument.scale_twist_path = Some(ScaleTwistPath::from_map_path_with_hints(
            &owned_path,
            Some(previous),
            &hints.iter().map(|h| h.value).collect::<Vec<_>>(),
        )?);
    } else {
        project.instrument.set_map_path(owned_path)?;
    }
    if let Some(path) = &mut project.instrument.scale_twist_path {
        for hint in hints {
            let node = path
                .nodes
                .iter_mut()
                .find(|n| n.id == hint.node_id)
                .ok_or("missing Scale/Twist node after edit")?;
            match hint.side {
                None => node.scale_twist = hint.value,
                Some(HandleSide::Incoming) => {
                    node.incoming
                        .as_mut()
                        .ok_or("missing incoming Scale/Twist control after edit")?
                        .scale_twist = hint.value
                }
                Some(HandleSide::Outgoing) => {
                    node.outgoing
                        .as_mut()
                        .ok_or("missing outgoing Scale/Twist control after edit")?
                        .scale_twist = hint.value
                }
            }
        }
    }
    CompiledProject::compile_reusing(project, Some(compiled))
}

pub fn view(compiled: &CompiledProject, axis: MapComponent) -> Result<serde_json::Value, String> {
    Ok(serde_json::json!({
        "project":compiled.project(),
        "c_path":compiled.project().instrument.map_path()?,
        "scale_twist_path":compiled.project().instrument.scale_twist_path,
        "nodes":project_nodes(compiled.project(),compiled.transport(),axis)?,
        "handles":project_handles(compiled.project(),compiled.transport())?,
        "diagnostics":compiled.map_path().map(|p| p.diagnostics()),
    }))
}
