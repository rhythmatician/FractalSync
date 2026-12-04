//! Native sensitivity planning input, compiled from the existing control graph.
//!
//! The graph's ordinary evaluator remains the value authority. Analytic scalar
//! and prepared-audio derivatives provide the time-dependent connection with
//! d epsilon / d path-clock. There is no frame-sampled metric automation.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::choreography_routing::{self as routing, Authored, Document, SignalSample};
use crate::project::{
    authored_is_identically_zero, clock_rate, CompiledAuthored, Project, SourceProvider,
};
use crate::project_audio::PreparedAudio;
use crate::project_map_path::PlanningSensitivitySchedule;
use crate::project_registry::SHORE_PERMEABILITY;
use crate::project_transport::{AutomationClock, CompiledTransport};

pub const VERSION: &str = "native-permeability/1";

pub fn default_metric() -> crate::project_map_path::PlanningSensitivityMetric {
    crate::project_map_path::PlanningSensitivityMetric {
        provider_version: "experimental-quartic-response-field/1;conformal".into(),
        epsilon: crate::project_registry::shore_permeability_descriptor().default,
        policy: crate::project_map_path::PlanningSensitivityPolicy::OperationalContinuation,
    }
}

#[derive(Clone, Debug)]
enum Source {
    Authored(CompiledAuthored),
    Audio(PreparedAudio),
}

impl Source {
    fn value_and_rate(&self, time: f64) -> Result<[f64; 2], String> {
        match self {
            Self::Authored(value) => value.value_and_rate(time),
            Self::Audio(value) => value.value_and_rate(time),
        }
    }
}

pub(crate) struct PreparedPlanning {
    pub schedule: Option<PlanningSensitivitySchedule>,
    pub missing_audio: Vec<String>,
    pub used_audio: BTreeSet<String>,
}

/// Preparing a document may precede decoding media. Such a document has an
/// authored-only path for editing, and performance evaluation is explicitly
/// unavailable until every active geometry dependency has been prepared.
pub(crate) fn compile(
    project: &Project,
    execution: &Document,
    controls: &BTreeMap<String, CompiledAuthored>,
    transport: &CompiledTransport,
    audio: &BTreeMap<String, PreparedAudio>,
) -> Result<PreparedPlanning, String> {
    if !project.has_shore_permeability() {
        return Ok(PreparedPlanning {
            schedule: None,
            missing_audio: Vec::new(),
            used_audio: BTreeSet::new(),
        });
    }
    let mut document = execution.clone();
    let mut sources = BTreeMap::new();
    let mut missing_audio = BTreeSet::new();
    let mut used_audio = BTreeSet::new();
    let mut source_ids = BTreeSet::new();
    let mut dependency_routes = Vec::new();
    for route in &document.routes {
        if route.parameter_id != SHORE_PERMEABILITY {
            continue;
        }
        dependency_routes.push(route.clone());
        if route.bypassed || authored_is_identically_zero(&route.depth.authored) {
            continue;
        }
        // The factor must be positive throughout the normalized source range,
        // not merely at a finite set of integration stages.
        if route.depth.bounds.min <= -1.0 {
            return Err(format!(
                "Shore permeability route {} needs depth bounds strictly above -1",
                route.id
            ));
        }
        source_ids.insert(route.source_id.clone());
    }
    dependency_routes.sort_by(|a, b| a.id.cmp(&b.id));
    let mut dependency_bindings = Vec::new();
    let mut dependency_audio = BTreeMap::new();
    for id in &source_ids {
        let binding = project
            .source_bindings
            .iter()
            .find(|b| &b.source_id == id)
            .ok_or_else(|| format!("missing Shore permeability source {id}"))?;
        dependency_bindings.push(binding.clone());
        match &binding.provider {
            SourceProvider::Authored { .. } => {
                sources.insert(id.clone(), Source::Authored(controls[id].clone()));
            }
            SourceProvider::AudioRms { .. } | SourceProvider::AudioRhythm { .. } => {
                used_audio.insert(id.clone());
                if let Some(prepared) = audio.get(id) {
                    prepared.validate()?;
                    sources.insert(id.clone(), Source::Audio(prepared.clone()));
                    dependency_audio.insert(id.clone(), prepared.clone());
                } else {
                    missing_audio.insert(id.clone());
                }
            }
        }
    }
    // Missing media is not substituted with silence in the performance.
    // The explicitly unready document still permits editing its baseline.
    if !missing_audio.is_empty() {
        for route in &mut document.routes {
            if route.parameter_id == SHORE_PERMEABILITY {
                route.bypassed = true;
            }
        }
    }
    let plan = routing::compile_parameter_plans(&document)?
        .into_iter()
        .find(|p| document.parameters[p.parameter_index].id == SHORE_PERMEABILITY)
        .ok_or("missing Shore permeability parameter plan")?;
    let clock = project
        .instrument
        .map_clock()
        .ok_or("Shore permeability requires a Map path")?;
    let parameter = &document.parameters[plan.parameter_index];
    let mut breakpoints = Vec::new();
    append_authored_breakpoints(
        &parameter.authored,
        transport,
        clock,
        project.duration_seconds,
        &mut breakpoints,
    )?;
    for route in &dependency_routes {
        if !route.bypassed && !authored_is_identically_zero(&route.depth.authored) {
            append_authored_breakpoints(
                &route.depth.authored,
                transport,
                clock,
                project.duration_seconds,
                &mut breakpoints,
            )?;
        }
    }
    for binding in &dependency_bindings {
        match &binding.provider {
            SourceProvider::Authored { value } => append_authored_breakpoints(
                value,
                transport,
                clock,
                project.duration_seconds,
                &mut breakpoints,
            )?,
            SourceProvider::AudioRms { .. } | SourceProvider::AudioRhythm { .. } => {
                if let Some(audio) = dependency_audio.get(&binding.source_id) {
                    for seconds in audio
                        .observation_times()
                        .filter(|&t| t <= project.duration_seconds)
                    {
                        breakpoints.push(transport.clock_position(clock, seconds)?);
                    }
                }
            }
        }
    }
    for &quarter_notes in transport.tempo_discontinuities() {
        let seconds = transport.quarter_notes_to_seconds(quarter_notes)?;
        if seconds <= project.duration_seconds {
            breakpoints.push(transport.clock_position(clock, seconds)?);
        }
    }
    let identity = format!(
        "{:x}",
        Sha256::digest(
            serde_json::to_vec(&(
                VERSION,
                parameter,
                &dependency_routes,
                &dependency_bindings,
                &dependency_audio,
                &missing_audio,
                clock,
                &project.transport,
                project.duration_seconds,
            ))
            .map_err(|e| e.to_string())?
        )
    );
    let relevant_ids: BTreeSet<_> = std::iter::once(SHORE_PERMEABILITY.to_string())
        .chain(
            dependency_routes
                .iter()
                .map(|r| r.depth.parameter_id.clone()),
        )
        .collect();
    let controls: BTreeMap<_, _> = relevant_ids
        .into_iter()
        .map(|id| (id.clone(), controls[&id].clone()))
        .collect();
    let transport = transport.clone();
    let duration = project.duration_seconds;
    let schedule = PlanningSensitivitySchedule::new(
        identity,
        Arc::new(move |path_time| {
            let seconds = match clock {
                AutomationClock::SongSeconds => path_time,
                AutomationClock::ScoreQuarterNotes => {
                    transport.quarter_notes_to_seconds(path_time)?
                }
            };
            // Remove only endpoint roundoff from composing two analytic clocks.
            let tolerance = 16.0 * f64::EPSILON * duration.max(1.0);
            if seconds < -tolerance || seconds > duration + tolerance {
                return Err("Shore permeability clock is outside the project".into());
            }
            let seconds = seconds.clamp(0.0, duration);
            let values: BTreeMap<_, _> = controls
                .iter()
                .map(|(id, control)| Ok((id.clone(), control.value_and_rate(seconds)?)))
                .collect::<Result<_, String>>()?;
            let source_values: BTreeMap<_, _> = sources
                .iter()
                .map(|(id, source)| Ok((id.clone(), source.value_and_rate(seconds)?)))
                .collect::<Result<_, String>>()?;
            let authored = values
                .iter()
                .map(|(id, value)| (id.clone(), value[0]))
                .collect();
            let signals = source_values
                .iter()
                .map(|(id, value)| (id.clone(), SignalSample::Valid { value: value[0] }))
                .collect();
            let projection =
                document.evaluate_indexed(&plan, seconds, &signals, true, Some(&authored))?;
            let epsilon = projection
                .resolved_physical
                .ok_or("unprepared Shore permeability source")?;
            let base = values[SHORE_PERMEABILITY];
            let mut log_rate = base[1] / base[0];
            for &index in &plan.composition_order {
                let route = &document.routes[plan.routes[index].route_index];
                if route.bypassed || authored_is_identically_zero(&route.depth.authored) {
                    continue;
                }
                let depth = values[&route.depth.parameter_id];
                let source = source_values
                    .get(&route.source_id)
                    .ok_or("unprepared Shore permeability derivative")?;
                log_rate +=
                    (depth[1] * source[0] + depth[0] * source[1]) / (1.0 + depth[0] * source[0]);
            }
            Ok([
                epsilon,
                epsilon * log_rate / clock_rate(&transport, clock, seconds)?,
            ])
        }),
    )?
    .with_breakpoints(breakpoints)?;
    Ok(PreparedPlanning {
        schedule: Some(schedule),
        missing_audio: missing_audio.into_iter().collect(),
        used_audio,
    })
}

fn append_authored_breakpoints(
    value: &Authored,
    transport: &CompiledTransport,
    path_clock: AutomationClock,
    duration: f64,
    output: &mut Vec<f64>,
) -> Result<(), String> {
    let (clock, times): (_, Vec<_>) = match value {
        Authored::Constant { .. } => return Ok(()),
        Authored::Envelope { keys, .. } => (
            AutomationClock::SongSeconds,
            keys.iter().map(|k| k.time).collect(),
        ),
        Authored::Spline { spline } => (
            spline.time_coordinate,
            spline.nodes.iter().map(|n| n.time).collect(),
        ),
        Authored::Bezier { bezier } => (
            bezier.time_coordinate,
            bezier.nodes.iter().map(|n| n.time).collect(),
        ),
        _ => return Err("unsupported sensitivity automation knots".into()),
    };
    for time in times {
        let seconds = match clock {
            AutomationClock::SongSeconds => time,
            AutomationClock::ScoreQuarterNotes => transport.quarter_notes_to_seconds(time)?,
        };
        if seconds <= duration {
            output.push(transport.clock_position(path_clock, seconds)?);
        }
    }
    Ok(())
}

/// Structural equality of the actual media recipe, excluding file locations,
/// editor layout, camera changes and other non-audio document state.
pub(crate) fn retained_audio(
    project: &Project,
    previous: &Project,
    audio: &BTreeMap<String, PreparedAudio>,
) -> BTreeMap<String, PreparedAudio> {
    audio
        .iter()
        .filter(|(id, _)| {
            crate::project_audio::binding_identity(project, id)
                .ok()
                .zip(crate::project_audio::binding_identity(previous, id).ok())
                .is_some_and(|(a, b)| a == b)
        })
        .map(|(id, value)| (id.clone(), value.clone()))
        .collect()
}
