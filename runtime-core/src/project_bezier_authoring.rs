//! Transactional control-polygon edits. Coordinates, clocks, coupling and
//! validation belong to Rust; the host only projects these values to pixels.
use crate::choreography_routing::{Authored, Bounds, Coordinate};
use crate::project::{CompiledProject, Project};
use crate::project_authoring::{self, ProjectedNodeEdit};
use crate::project_bezier::{BezierCurve, BezierHandle, BezierNode, CompiledBezier};
use crate::project_map_authoring::HandleSide;
use crate::project_spline::{EndpointContinuation, SplineCoordinate};
use crate::project_transport::{AutomationClock, CompiledTransport};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum BezierEdit {
    Inspect,
    Convert {
        clock: AutomationClock,
        coordinate: SplineCoordinate,
        id_prefix: String,
    },
    Move {
        nodes: Vec<ProjectedNodeEdit>,
    },
    Handle {
        node_id: String,
        side: HandleSide,
        time_seconds: f64,
        physical_value: f64,
    },
    Insert {
        node_id: String,
        time_seconds: f64,
        physical_value: Option<f64>,
    },
    Delete {
        node_ids: Vec<String>,
    },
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

fn physical(value: f64, coordinate: SplineCoordinate) -> Result<f64, String> {
    let value = if coordinate == SplineCoordinate::NaturalLog {
        value.exp()
    } else {
        value
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err("Bézier value exceeds finite precision".into())
    }
}

fn authored(value: f64, coordinate: SplineCoordinate) -> Result<f64, String> {
    if !value.is_finite() || (coordinate == SplineCoordinate::NaturalLog && value <= 0.0) {
        return Err("Bézier value must be finite and positive in logarithmic coordinates".into());
    }
    Ok(if coordinate == SplineCoordinate::NaturalLog {
        value.ln()
    } else {
        value
    })
}

fn checked_time(project: &Project, time: f64) -> Result<(), String> {
    if time.is_finite() && (0.0..=project.duration_seconds).contains(&time) {
        Ok(())
    } else {
        Err("Bézier time must be within the project duration".into())
    }
}

fn velocity(node: &BezierNode) -> f64 {
    node.outgoing
        .as_ref()
        .or(node.incoming.as_ref())
        .map(|h| (h.value - node.value) / (h.time - node.time))
        .unwrap_or(0.0)
}

fn make_handle(node: &BezierNode, time: f64, velocity: f64) -> BezierHandle {
    BezierHandle {
        time,
        value: node.value + (time - node.time) * velocity,
    }
}

fn add_default_controls(curve: &mut BezierCurve, velocities: &[f64]) {
    for i in 0..curve.nodes.len() {
        let time = curve.nodes[i].time;
        curve.nodes[i].incoming = i.checked_sub(1).map(|j| {
            make_handle(
                &curve.nodes[i],
                time + (curve.nodes[j].time - time) / 3.0,
                velocities[i],
            )
        });
        curve.nodes[i].outgoing = curve.nodes.get(i + 1).map(|next| {
            make_handle(
                &curve.nodes[i],
                time + (next.time - time) / 3.0,
                velocities[i],
            )
        });
    }
}

fn natural_coordinate(project: &Project, id: &str) -> SplineCoordinate {
    if let Some(d) = project.registry().into_iter().find(|d| d.id == id) {
        if d.edit_coordinate == Coordinate::NaturalLog {
            return SplineCoordinate::NaturalLog;
        }
        if d.id == "camera.rotation" {
            return SplineCoordinate::UnwrappedRadians;
        }
    }
    // Route depths and normalized authored sources use additive coordinates.
    SplineCoordinate::Linear
}

/// Conversion is explicit: it preserves nodes and tangents, then reconstructs
/// the intervening curve using the new control-polygon policy. It is never a
/// migration side effect and does not claim to preserve old higher jets.
fn convert(
    value: &Authored,
    bounds: &Bounds,
    duration: f64,
    transport: &CompiledTransport,
    clock: AutomationClock,
    coordinate: SplineCoordinate,
    prefix: &str,
) -> Result<BezierCurve, String> {
    if let Authored::Bezier { bezier } = value {
        if bezier.time_coordinate == clock && bezier.coordinate == coordinate {
            return Ok(bezier.clone());
        }
        let mut result = bezier.clone();
        for node in &mut result.nodes {
            let old_seconds = seconds(transport, bezier.time_coordinate, node.time)?;
            let physical_value = physical(node.value, bezier.coordinate)?;
            let mut slope = velocity(node);
            if bezier.coordinate == SplineCoordinate::NaturalLog {
                slope *= physical_value;
            }
            if coordinate == SplineCoordinate::NaturalLog {
                slope /= physical_value;
            }
            if bezier.time_coordinate != clock {
                let rate = transport.tempo_at_seconds(old_seconds)? / 60.0;
                slope *= if clock == AutomationClock::SongSeconds {
                    rate
                } else {
                    rate.recip()
                };
            }
            node.time = transport.clock_position(clock, old_seconds)?;
            node.value = authored(physical_value, coordinate)?;
            for handle in [&mut node.incoming, &mut node.outgoing]
                .into_iter()
                .flatten()
            {
                handle.time = transport.clock_position(
                    clock,
                    seconds(transport, bezier.time_coordinate, handle.time)?,
                )?;
                handle.value = node.value + (handle.time - node.time) * slope;
            }
        }
        result.time_coordinate = clock;
        result.coordinate = coordinate;
        return Ok(result);
    }
    let Authored::Spline { spline } = project_authoring::to_spline(
        value,
        bounds,
        duration,
        transport,
        clock,
        coordinate,
        EndpointContinuation::Taylor,
        prefix,
    )?
    else {
        unreachable!()
    };
    let velocities = spline.nodes.iter().map(|n| n.velocity).collect::<Vec<_>>();
    let mut result = BezierCurve {
        time_coordinate: clock,
        coordinate,
        nodes: spline
            .nodes
            .into_iter()
            .map(|n| BezierNode {
                id: n.id,
                time: n.time,
                value: n.value,
                incoming: None,
                outgoing: None,
            })
            .collect(),
    };
    add_default_controls(&mut result, &velocities);
    Ok(result)
}

/// Return a fully validated draft. An error leaves the installed project,
/// caches and undo history untouched.
pub fn edit(
    compiled: &CompiledProject,
    id: &str,
    action: &BezierEdit,
    dsp_bounds: Option<Bounds>,
) -> Result<CompiledProject, String> {
    if matches!(action, BezierEdit::Inspect) {
        return Ok(compiled.clone());
    }
    let project = compiled.project();
    let (value, existing_bounds) = project.authored_control(id)?;
    let bounds = dsp_bounds.as_ref().unwrap_or(&existing_bounds);
    let transport = compiled.transport();
    let mut curve = match action {
        BezierEdit::Convert { clock, coordinate, id_prefix } => convert(&value, bounds,
            project.duration_seconds, transport, *clock, *coordinate, id_prefix)?,
        _ => match &value {
            Authored::Bezier { bezier } => bezier.clone(),
            Authored::Constant { .. } if matches!(action, BezierEdit::Insert { .. }) =>
                convert(&value, bounds, project.duration_seconds, transport, AutomationClock::SongSeconds,
                    natural_coordinate(project, id), &format!("{id}.bezier"))?,
            _ => return Err("Select Bézier handles to convert this automation before editing its control points".into()),
        },
    };
    match action {
        BezierEdit::Inspect | BezierEdit::Convert { .. } => (),
        BezierEdit::Move { nodes } => {
            let mut seen = BTreeSet::new();
            for change in nodes {
                if !seen.insert(&change.id) {
                    return Err("duplicate Bézier node edit".into());
                }
                checked_time(project, change.time_seconds)?;
                let node = curve
                    .nodes
                    .iter_mut()
                    .find(|n| n.id == change.id)
                    .ok_or("unknown Bézier node")?;
                let time = if change.time_seconds
                    == seconds(transport, curve.time_coordinate, node.time)?
                {
                    node.time
                } else {
                    transport.clock_position(curve.time_coordinate, change.time_seconds)?
                };
                let value = if change.physical_value == physical(node.value, curve.coordinate)? {
                    node.value
                } else {
                    authored(change.physical_value, curve.coordinate)?
                };
                let dt = time - node.time;
                let dv = value - node.value;
                for h in [&mut node.incoming, &mut node.outgoing]
                    .into_iter()
                    .flatten()
                {
                    if dt != 0.0 {
                        h.time += dt;
                    }
                    if dv != 0.0 {
                        h.value += dv;
                    }
                }
                node.time = time;
                node.value = value;
            }
            // Node ordering is an authored constraint; crossing another node
            // must not silently attach its handles to a different neighbor.
        }
        BezierEdit::Handle {
            node_id,
            side,
            time_seconds,
            physical_value,
        } => {
            checked_time(project, *time_seconds)?;
            let node = curve
                .nodes
                .iter_mut()
                .find(|n| n.id == *node_id)
                .ok_or("unknown Bézier node")?;
            let current = match side {
                HandleSide::Incoming => &node.incoming,
                HandleSide::Outgoing => &node.outgoing,
            }
            .as_ref()
            .ok_or("No Bézier handle exists on this side")?
            .clone();
            let time = if *time_seconds == seconds(transport, curve.time_coordinate, current.time)?
            {
                current.time
            } else {
                transport.clock_position(curve.time_coordinate, *time_seconds)?
            };
            let value = if *physical_value == physical(current.value, curve.coordinate)? {
                current.value
            } else {
                authored(*physical_value, curve.coordinate)?
            };
            if time == node.time {
                return Err("A timeline handle needs a nonzero time reach".into());
            }
            let slope = (value - node.value) / (time - node.time);
            let (selected, opposite) = match side {
                HandleSide::Incoming => (&mut node.incoming, &mut node.outgoing),
                HandleSide::Outgoing => (&mut node.outgoing, &mut node.incoming),
            };
            *selected
                .as_mut()
                .ok_or("No Bézier handle exists on this side")? = BezierHandle { time, value };
            if let Some(other) = opposite
                .as_mut()
                .filter(|_| current.time != time || current.value != value)
            {
                other.value = node.value + (other.time - node.time) * slope;
            }
        }
        BezierEdit::Insert {
            node_id,
            time_seconds,
            physical_value,
        } => {
            checked_time(project, *time_seconds)?;
            let time = transport.clock_position(curve.time_coordinate, *time_seconds)?;
            if curve
                .nodes
                .iter()
                .any(|n| n.id == *node_id || n.time == time)
            {
                return Err("A Bézier node already has this ID or time".into());
            }
            let duration =
                transport.clock_position(curve.time_coordinate, project.duration_seconds)?;
            let sampled =
                CompiledBezier::compile(&curve, bounds, duration)?.coordinate_jet(time)?;
            let velocities: BTreeMap<_, _> = curve
                .nodes
                .iter()
                .map(|n| (n.id.clone(), velocity(n)))
                .collect();
            let value = physical_value
                .map(|v| authored(v, curve.coordinate))
                .transpose()?
                .unwrap_or(sampled[0]);
            curve.nodes.push(BezierNode {
                id: node_id.clone(),
                time,
                value,
                incoming: None,
                outgoing: None,
            });
            curve.nodes.sort_by(|a, b| a.time.total_cmp(&b.time));
            let i = curve.nodes.iter().position(|n| n.id == *node_id).unwrap();
            if i > 0 {
                let h = (time - curve.nodes[i - 1].time) / 3.0;
                let left = &mut curve.nodes[i - 1];
                left.outgoing = Some(make_handle(left, left.time + h, velocities[&left.id]));
                curve.nodes[i].incoming = Some(make_handle(&curve.nodes[i], time - h, sampled[1]));
            }
            if i + 1 < curve.nodes.len() {
                let h = (curve.nodes[i + 1].time - time) / 3.0;
                let right = &mut curve.nodes[i + 1];
                right.incoming = Some(make_handle(right, right.time - h, velocities[&right.id]));
                curve.nodes[i].outgoing = Some(make_handle(&curve.nodes[i], time + h, sampled[1]));
            }
        }
        BezierEdit::Delete { node_ids } => {
            let ids: BTreeSet<_> = node_ids.iter().collect();
            if ids.is_empty()
                || ids.len() != node_ids.len()
                || ids
                    .iter()
                    .any(|id| !curve.nodes.iter().any(|n| &n.id == *id))
            {
                return Err("invalid Bézier node deletion".into());
            }
            let old_edges: BTreeSet<_> = curve
                .nodes
                .windows(2)
                .map(|p| (p[0].id.clone(), p[1].id.clone()))
                .collect();
            let velocities: BTreeMap<_, _> = curve
                .nodes
                .iter()
                .map(|n| (n.id.clone(), velocity(n)))
                .collect();
            curve.nodes.retain(|n| !ids.contains(&n.id));
            if curve.nodes.is_empty() {
                return Err("A Bézier curve must retain at least one node".into());
            }
            curve.nodes.first_mut().unwrap().incoming = None;
            curve.nodes.last_mut().unwrap().outgoing = None;
            for i in 0..curve.nodes.len().saturating_sub(1) {
                if old_edges.contains(&(curve.nodes[i].id.clone(), curve.nodes[i + 1].id.clone())) {
                    continue;
                }
                let h = (curve.nodes[i + 1].time - curve.nodes[i].time) / 3.0;
                let left = &mut curve.nodes[i];
                left.outgoing = Some(make_handle(left, left.time + h, velocities[&left.id]));
                let right = &mut curve.nodes[i + 1];
                right.incoming = Some(make_handle(right, right.time - h, velocities[&right.id]));
            }
        }
    }
    let mut candidate = project.clone();
    candidate.set_authored_control(id, Authored::Bezier { bezier: curve }, dsp_bounds)?;
    CompiledProject::compile_reusing(candidate, Some(compiled))
}

pub fn view(compiled: &CompiledProject, id: &str) -> Result<Value, String> {
    let (value, _) = compiled.project().authored_control(id)?;
    let mut nodes = Vec::new();
    let mut handles = Vec::new();
    if let Authored::Bezier { bezier } = &value {
        for n in &bezier.nodes {
            nodes.push(json!({"id":n.id,"time":n.time,"value":n.value,
                "time_seconds":seconds(compiled.transport(),bezier.time_coordinate,n.time)?,
                "physical_value":physical(n.value,bezier.coordinate)?}));
            for (side, handle) in [
                (HandleSide::Incoming, &n.incoming),
                (HandleSide::Outgoing, &n.outgoing),
            ] {
                if let Some(h) = handle {
                    handles.push(
                        json!({"node_id":n.id,"side":side,"time":h.time,"value":h.value,
                        "time_seconds":seconds(compiled.transport(),bezier.time_coordinate,h.time)?,
                        "physical_value":physical(h.value,bezier.coordinate)?}),
                    );
                }
            }
        }
    }
    Ok(json!({"project":compiled.project(),"authored":value,"nodes":nodes,"handles":handles}))
}
