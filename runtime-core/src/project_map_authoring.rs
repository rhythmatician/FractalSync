//! Transactional Map path edits and timeline projections. The host owns
//! pointer capture/history; all coordinate and clock semantics stay in Rust.
use crate::choreography_routing::Authored;
use crate::project::{CompiledProject, Project};
use crate::project_map_path::{MapNode, MapPath};
use crate::project_registry::{is_seed_projection, MapComponent};
use crate::project_transport::{AutomationClock, CompiledTransport};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedEdit {
    pub id: String,
    pub time_seconds: f64,
    pub physical_value: f64,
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
    Move {
        axis: MapComponent,
        nodes: Vec<ProjectedEdit>,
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
}

impl MapEdit {
    pub fn axis(&self) -> MapComponent {
        match *self {
            Self::Inspect { axis }
            | Self::Constant { axis, .. }
            | Self::Convert { axis, .. }
            | Self::Move { axis, .. }
            | Self::Insert { axis, .. }
            | Self::Delete { axis, .. } => axis,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ProjectedNode {
    pub id: String,
    pub time: f64,
    pub time_seconds: f64,
    pub c: [f64; 2],
    pub physical_value: f64,
}

pub fn project_nodes(
    project: &Project,
    transport: &CompiledTransport,
    axis: MapComponent,
) -> Result<Vec<ProjectedNode>, String> {
    let path = project
        .instrument
        .c_path
        .as_ref()
        .ok_or("This project retains legacy Cartesian c authoring")?;
    path.nodes
        .iter()
        .map(|n| {
            Ok(ProjectedNode {
                id: n.id.clone(),
                time: n.time,
                time_seconds: seconds(transport, path.time_coordinate, n.time)?,
                c: n.c,
                physical_value: n.c[axis.index()],
            })
        })
        .collect()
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

/// No installed document is mutated. The returned candidate has passed the
/// same path solver, clock and branch certificates as playback/export.
pub fn edit(compiled: &CompiledProject, action: &MapEdit) -> Result<CompiledProject, String> {
    let axis = action.axis();
    let mut project = compiled.project().clone();
    if project.instrument.c_path.is_none() {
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
        project.instrument.c_path = Some(MapPath::constant(c));
    }
    let duration_seconds = project.duration_seconds;
    let transport = compiled.transport();
    let path = project
        .instrument
        .c_path
        .as_mut()
        .expect("path established above");
    match action {
        MapEdit::Inspect { .. } => return Ok(compiled.clone()),
        MapEdit::Constant {
            value,
            time_seconds,
            ..
        } => {
            checked_seconds(compiled.project(), *time_seconds)?;
            if !value.is_finite() {
                return Err("Map coordinate must be finite".into());
            }
            let mut c = compiled.authored_c(*time_seconds)?;
            c[axis.index()] = *value;
            let id = path
                .nodes
                .first()
                .ok_or("Map path has no nodes")?
                .id
                .clone();
            path.nodes = vec![MapNode { id, time: 0.0, c }];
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
                        node.time = transport.clock_position(*clock, t)?;
                    }
                    path.time_coordinate = *clock;
                }
            }
            if path.nodes.len() == 1 {
                let first = &mut path.nodes[0];
                first.time = 0.0;
                let c = first.c;
                path.nodes.push(MapNode {
                    id: format!("{id_prefix}.end"),
                    time: transport.clock_position(path.time_coordinate, duration_seconds)?,
                    c,
                });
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
                node.time = transport.clock_position(path.time_coordinate, change.time_seconds)?;
                node.c[axis.index()] = change.physical_value;
            }
            path.nodes.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        MapEdit::Insert {
            node_id,
            time_seconds,
            physical_value,
            ..
        } => {
            checked_seconds(compiled.project(), *time_seconds)?;
            let mut c = compiled.authored_c(*time_seconds)?;
            if let Some(value) = physical_value {
                if !value.is_finite() {
                    return Err("Map coordinate must be finite".into());
                }
                c[axis.index()] = *value;
            }
            path.nodes.push(MapNode {
                id: node_id.clone(),
                time: transport.clock_position(path.time_coordinate, *time_seconds)?,
                c,
            });
            path.nodes.sort_by(|a, b| a.time.total_cmp(&b.time));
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
            path.nodes.retain(|n| !ids.contains(&n.id));
            if path.nodes.is_empty() {
                return Err("A Map path must retain at least one node".into());
            }
        }
    }
    CompiledProject::compile_reusing(project, Some(compiled))
}

pub fn view(compiled: &CompiledProject, axis: MapComponent) -> Result<serde_json::Value, String> {
    Ok(serde_json::json!({
        "project":compiled.project(),
        "c_path":compiled.project().instrument.c_path,
        "nodes":project_nodes(compiled.project(),compiled.transport(),axis)?,
        "diagnostics":compiled.map_path().map(|p| p.diagnostics()),
    }))
}
