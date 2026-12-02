//! Rust-owned authoring transformations shared by the native GUI and CLI.
//!
//! Converting coordinates preserves physical node values and derivatives at
//! the nodes. A polynomial in ln(value) is not a polynomial in value, so changing
//! that coordinate intentionally reconstructs the spans between nodes. Clock
//! conversion is exact within each constant-tempo span; validation rejects
//! score bindings that would break C³ at a hard tempo change.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::choreography_routing::{Authored, Bounds, Interpolation};
use crate::project::CompiledAuthored;
use crate::project_spline::{
    CompiledSpline, EndpointContinuation, JetNode, Spline, SplineCoordinate,
};
use crate::project_transport::{AutomationClock, CompiledTransport};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoringNode {
    pub id: String,
    /// Position and derivatives in the curve's persisted clock and coordinate.
    pub time: f64,
    pub value: f64,
    pub velocity: f64,
    pub acceleration: f64,
    pub jerk: f64,
    /// GUI projection, computed in Rust without modifying the saved jets.
    pub time_seconds: f64,
    pub physical_value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedNodeEdit {
    pub id: String,
    pub time_seconds: f64,
    pub physical_value: f64,
}

/// Insert a knot at a physical playback time. With no explicit value, use the
/// analytic jet of the existing segment, so subdivision preserves its curve.
/// A clicked value deliberately creates a zero-jet knot in the same clock.
#[allow(clippy::too_many_arguments)]
pub fn insert_node(
    authored: &Authored,
    bounds: &Bounds,
    duration_seconds: f64,
    transport: &CompiledTransport,
    node_id: &str,
    time_seconds: f64,
    physical_value: Option<f64>,
) -> Result<Authored, String> {
    CompiledAuthored::compile(authored, bounds, duration_seconds, transport)?;
    if node_id.trim().is_empty()
        || node_id.trim() != node_id
        || node_id.chars().any(char::is_control)
    {
        return Err("new spline node requires a valid persistent ID".into());
    }
    if !time_seconds.is_finite() || time_seconds < 0.0 || time_seconds > duration_seconds {
        return Err("new spline node is outside the project duration".into());
    }
    let Authored::Spline { spline } = authored else {
        return Err("analytic knot insertion requires a Hermite spline".into());
    };
    let time = transport.clock_position(spline.time_coordinate, time_seconds)?;
    if spline
        .nodes
        .iter()
        .any(|n| n.id == node_id || n.time == time)
    {
        return Err("a spline node already has this ID or time".into());
    }
    let duration = transport.clock_position(spline.time_coordinate, duration_seconds)?;
    let jet = if let Some(value) = physical_value {
        [from_physical(value, spline.coordinate)?, 0.0, 0.0, 0.0]
    } else {
        CompiledSpline::compile(spline, bounds, duration)?.coordinate_jet(time)?
    };
    let mut edited = spline.clone();
    edited.nodes.push(JetNode {
        id: node_id.into(),
        time,
        value: jet[0],
        velocity: jet[1],
        acceleration: jet[2],
        jerk: jet[3],
    });
    edited.nodes.sort_by(|a, b| a.time.total_cmp(&b.time));
    let result = Authored::Spline { spline: edited };
    CompiledAuthored::compile(&result, bounds, duration_seconds, transport)?;
    Ok(result)
}

/// Convert an authored curve to explicit node jets. Coordinate conversion
/// preserves each node's physical derivatives, and clock conversion applies
/// d/dq = (dt/dq) d/dt using the reference tempo at that node. Nonlinear
/// coordinate changes can change the reconstructed spans, so the entire result
/// is checked again against bounds and the project transport.
#[allow(clippy::too_many_arguments)]
pub fn to_spline(
    authored: &Authored,
    bounds: &Bounds,
    duration_seconds: f64,
    transport: &CompiledTransport,
    clock: AutomationClock,
    coordinate: SplineCoordinate,
    continuation: EndpointContinuation,
    id_prefix: &str,
) -> Result<Authored, String> {
    CompiledAuthored::compile(authored, bounds, duration_seconds, transport)?;
    let (old_clock, old_coordinate, nodes) = match authored {
        Authored::Constant { value } => {
            if id_prefix.is_empty() {
                return Err("new spline nodes require a nonempty ID prefix".into());
            }
            let nodes = [0.0, duration_seconds]
                .into_iter()
                .enumerate()
                .map(|(index, time)| JetNode {
                    id: format!("{id_prefix}.{index}"),
                    time,
                    value: *value,
                    velocity: 0.0,
                    acceleration: 0.0,
                    jerk: 0.0,
                })
                .collect();
            (
                AutomationClock::SongSeconds,
                SplineCoordinate::Linear,
                nodes,
            )
        }
        Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            fallback: Some(value),
        } if keys.is_empty() => {
            return to_spline(
                &Authored::Constant { value: *value },
                bounds,
                duration_seconds,
                transport,
                clock,
                coordinate,
                continuation,
                id_prefix,
            );
        }
        Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            ..
        } => {
            let nodes = keys
                .iter()
                .map(|key| JetNode {
                    id: key.id.clone(),
                    time: key.time,
                    value: key.value,
                    velocity: 0.0,
                    acceleration: 0.0,
                    jerk: 0.0,
                })
                .collect();
            (
                AutomationClock::SongSeconds,
                SplineCoordinate::Linear,
                nodes,
            )
        }
        Authored::Spline { spline } => (
            spline.time_coordinate,
            spline.coordinate,
            spline.nodes.clone(),
        ),
        _ => {
            return Err(
                "native spline conversion supports constants, septic envelopes and splines".into(),
            )
        }
    };
    let nodes = nodes
        .into_iter()
        .map(|node| {
            let seconds = to_seconds(old_clock, node.time, transport)?;
            let time = if old_clock == clock {
                node.time
            } else {
                transport.clock_position(clock, seconds)?
            };
            let mut jet = transform_coordinate(
                [node.value, node.velocity, node.acceleration, node.jerk],
                old_coordinate,
                coordinate,
            )?;
            if old_clock != clock {
                let quarter_notes_per_second = transport.tempo_at_seconds(seconds)? / 60.0;
                let factor = if old_clock == AutomationClock::SongSeconds {
                    quarter_notes_per_second.recip()
                } else {
                    quarter_notes_per_second
                };
                jet[1] *= factor;
                jet[2] *= factor * factor;
                jet[3] *= factor * factor * factor;
            }
            if jet.iter().any(|value| !value.is_finite()) {
                return Err("node derivative conversion exceeded finite precision".into());
            }
            Ok(JetNode {
                id: node.id,
                time,
                value: jet[0],
                velocity: jet[1],
                acceleration: jet[2],
                jerk: jet[3],
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let converted = Authored::Spline {
        spline: Spline {
            time_coordinate: clock,
            coordinate,
            continuation,
            nodes,
        },
    };
    CompiledAuthored::compile(&converted, bounds, duration_seconds, transport)?;
    Ok(converted)
}

/// Project the persisted knots to GUI seconds/physical values, retaining the
/// original derivative units and values beside that projection.
pub fn project_nodes(
    authored: &Authored,
    transport: &CompiledTransport,
) -> Result<Vec<AuthoringNode>, String> {
    match authored {
        Authored::Constant { .. } => Ok(Vec::new()),
        Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            ..
        } => keys
            .iter()
            .map(|key| {
                finite_physical(key.value)?;
                Ok(AuthoringNode {
                    id: key.id.clone(),
                    time: key.time,
                    value: key.value,
                    velocity: 0.0,
                    acceleration: 0.0,
                    jerk: 0.0,
                    time_seconds: to_seconds(AutomationClock::SongSeconds, key.time, transport)?,
                    physical_value: key.value,
                })
            })
            .collect(),
        Authored::Spline { spline } => spline
            .nodes
            .iter()
            .map(|node| {
                if node.jet().iter().any(|value| !value.is_finite()) {
                    return Err("node values and derivatives must be finite".into());
                }
                Ok(AuthoringNode {
                    id: node.id.clone(),
                    time: node.time,
                    value: node.value,
                    velocity: node.velocity,
                    acceleration: node.acceleration,
                    jerk: node.jerk,
                    time_seconds: to_seconds(spline.time_coordinate, node.time, transport)?,
                    physical_value: to_physical(node.value, spline.coordinate)?,
                })
            })
            .collect(),
        _ => Err("native node projection supports constants, septic envelopes and splines".into()),
    }
}

/// Apply GUI time/value edits without zeroing or reinterpreting saved jets.
/// The caller must compile the edited authored curve/project before accepting
/// it, since movement can violate ordering, bounds, or tempo continuity.
pub fn edit_projected_nodes(
    authored: &Authored,
    edits: Vec<ProjectedNodeEdit>,
    transport: &CompiledTransport,
) -> Result<Authored, String> {
    if edits.is_empty() {
        return Ok(authored.clone());
    }
    let mut by_id = BTreeMap::new();
    for edit in edits {
        finite_physical(edit.physical_value)?;
        transport.clock_position(AutomationClock::SongSeconds, edit.time_seconds)?;
        if edit.id.is_empty() || by_id.insert(edit.id.clone(), edit).is_some() {
            return Err("node edits require unique nonempty IDs".into());
        }
    }
    let mut seen = BTreeSet::new();
    let mut edited = authored.clone();
    match &mut edited {
        Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            ..
        } => {
            for key in keys.iter_mut() {
                if let Some(edit) = by_id.get(&key.id) {
                    seen.insert(key.id.clone());
                    key.time = edit.time_seconds;
                    key.value = edit.physical_value;
                }
            }
            keys.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        Authored::Spline { spline } => {
            for node in &mut spline.nodes {
                if let Some(edit) = by_id.get(&node.id) {
                    seen.insert(node.id.clone());
                    // A time-only edit must not round-trip the coordinate
                    // value, and submitting unchanged projections must not
                    // perturb a persisted score position through clock math.
                    if edit.time_seconds
                        != to_seconds(spline.time_coordinate, node.time, transport)?
                    {
                        node.time =
                            transport.clock_position(spline.time_coordinate, edit.time_seconds)?;
                    }
                    if edit.physical_value != to_physical(node.value, spline.coordinate)? {
                        node.value = from_physical(edit.physical_value, spline.coordinate)?;
                    }
                }
            }
            spline.nodes.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        _ => return Err("convert the authored value to a spline before editing nodes".into()),
    }
    if seen.len() != by_id.len() {
        return Err("node edit references an unknown node ID".into());
    }
    Ok(edited)
}

fn to_seconds(
    clock: AutomationClock,
    position: f64,
    transport: &CompiledTransport,
) -> Result<f64, String> {
    match clock {
        AutomationClock::SongSeconds => transport.clock_position(clock, position),
        AutomationClock::ScoreQuarterNotes => transport.quarter_notes_to_seconds(position),
    }
}

fn finite_physical(value: f64) -> Result<f64, String> {
    if !value.is_finite() {
        return Err("node values must be finite".into());
    }
    Ok(value)
}

fn to_physical(value: f64, coordinate: SplineCoordinate) -> Result<f64, String> {
    finite_physical(value)?;
    match coordinate {
        SplineCoordinate::NaturalLog => {
            let physical = finite_physical(value.exp())?;
            if physical <= 0.0 {
                return Err("log-coordinate nodes require positive physical values".into());
            }
            Ok(physical)
        }
        SplineCoordinate::Linear | SplineCoordinate::UnwrappedRadians => Ok(value),
    }
}

fn from_physical(value: f64, coordinate: SplineCoordinate) -> Result<f64, String> {
    finite_physical(value)?;
    match coordinate {
        SplineCoordinate::NaturalLog => {
            if value <= 0.0 {
                return Err("log-coordinate nodes require positive physical values".into());
            }
            Ok(value.ln())
        }
        SplineCoordinate::Linear | SplineCoordinate::UnwrappedRadians => Ok(value),
    }
}

fn transform_coordinate(
    jet: [f64; 4],
    old: SplineCoordinate,
    new: SplineCoordinate,
) -> Result<[f64; 4], String> {
    if jet.iter().any(|value| !value.is_finite()) {
        return Err("node values and derivatives must be finite".into());
    }
    if old == new {
        return Ok(jet);
    }
    let physical = if old == SplineCoordinate::NaturalLog {
        let value = to_physical(jet[0], old)?;
        [
            value,
            value * jet[1],
            value * (jet[2] + jet[1] * jet[1]),
            value * (jet[3] + 3.0 * jet[1] * jet[2] + jet[1].powi(3)),
        ]
    } else {
        jet
    };
    let converted = if new == SplineCoordinate::NaturalLog {
        let value = from_physical(physical[0], new)?;
        let velocity = physical[1] / physical[0];
        let acceleration_ratio = physical[2] / physical[0];
        [
            value,
            velocity,
            acceleration_ratio - velocity * velocity,
            physical[3] / physical[0] - 3.0 * velocity * acceleration_ratio
                + 2.0 * velocity.powi(3),
        ]
    } else {
        physical
    };
    if converted.iter().any(|value| !value.is_finite()) {
        return Err("node coordinate conversion exceeded finite precision".into());
    }
    Ok(converted)
}
