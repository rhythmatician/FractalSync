//! Bounded, sampled preflight of inverse camera references on the resolved
//! song trajectory. This is not a continuous-time or floating-point certificate.
//! The evaluator must use the same prepared sources as preview/export.
use serde::Serialize;

use crate::choreography_routing::Authored;
use crate::project::{CompiledProject, SourceProvider};
use crate::project_transport::{AutomationClock, CompiledTransport};

pub const MAX_STEP_SECONDS: f64 = 1.0 / 120.0;
pub const MAX_SAMPLES: usize = 250_000;

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct Interval {
    pub start_seconds: f64,
    pub end_seconds: f64,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Report {
    pub method: &'static str,
    pub start_seconds: f64,
    pub end_seconds: f64,
    /// Only these intervals were checked. Gaps between released references
    /// are deliberately excluded from max_gap_seconds.
    pub intervals: Vec<Interval>,
    pub sample_count: usize,
    pub max_gap_seconds: f64,
}

fn seconds(transport: &CompiledTransport, clock: AutomationClock, time: f64) -> Result<f64, String> {
    match clock {
        AutomationClock::SongSeconds => Ok(time),
        AutomationClock::ScoreQuarterNotes => transport.quarter_notes_to_seconds(time),
    }
}

fn boundary(times: &mut Vec<f64>, time: f64) {
    // Include both sides of a discrete routing/segment boundary, including a
    // window shorter than the regular grid spacing. Ordinary curve knots and
    // audio observations are continuous and need only their exact time.
    times.extend([time.next_down(), time, time.next_up()]);
}

fn authored_times(value: &Authored, transport: &CompiledTransport, times: &mut Vec<f64>) -> Result<(), String> {
    match value {
        Authored::Envelope { keys, .. } => times.extend(keys.iter().map(|key| key.time)),
        Authored::Bezier { bezier } => {
            for node in &bezier.nodes {
                times.push(seconds(transport, bezier.time_coordinate, node.time)?);
            }
        }
        Authored::Spline { spline } => {
            for node in &spline.nodes {
                times.push(seconds(transport, spline.time_coordinate, node.time)?);
            }
        }
        Authored::Segmented { segments } => {
            for segment in segments {
                boundary(times, segment.first_frame as f64 / f64::from(segment.fps));
                boundary(times, segment.end_frame_exclusive as f64 / f64::from(segment.fps));
                authored_times(&segment.value, transport, times)?;
            }
        }
        Authored::Constant { .. } | Authored::Analytic { .. } | Authored::BoundAnalytic { .. } => {}
    }
    Ok(())
}

/// Resolve every sample inside the inverse references' active intervals,
/// including the full outgoing release/retarget transition. Callback errors
/// reject the draft with the first failing song time. No validation status is
/// saved in the document; subsequent edits and audio preparation require a new
/// check, and ordinary frame evaluation continues to enforce the local guard.
pub fn validate(
    compiled: &CompiledProject,
    start_seconds: f64,
    end_seconds: f64,
    audio_observation_times: &[f64],
    mut evaluate: impl FnMut(f64) -> Result<(), String>,
) -> Result<Option<Report>, String> {
    let project = compiled.project();
    if !start_seconds.is_finite() || !end_seconds.is_finite() || start_seconds < 0.0
        || start_seconds > end_seconds || end_seconds > project.duration_seconds
    {
        return Err("invalid landmark validation interval".into());
    }
    let Some(camera) = &project.landmark_camera else { return Ok(None) };
    let mut intervals: Vec<Interval> = Vec::new();
    for (index, event) in camera.events.iter().enumerate() {
        if !event.target.is_inverse() { continue; }
        let from = event.time_seconds.max(start_seconds);
        let next = camera.events.get(index + 1);
        let active_end = next.map_or(project.duration_seconds,
            |event| event.time_seconds + event.transition_seconds);
        let to = active_end.min(end_seconds);
        // At an outgoing transition's exact end the old reference no longer
        // contributes. A check starting there must not resurrect that interval.
        if from > to || (next.is_some() && from >= active_end) { continue; }
        if let Some(last) = intervals.last_mut().filter(|last| from <= last.end_seconds) {
            last.end_seconds = last.end_seconds.max(to);
        } else {
            intervals.push(Interval { start_seconds: from, end_seconds: to });
        }
    }
    if intervals.is_empty() { return Ok(None); }

    let mut knots = Vec::new();
    let transport = compiled.transport();
    for parameter in &project.routing.parameters {
        authored_times(&parameter.authored, transport, &mut knots)?;
    }
    for route in &project.routing.routes {
        authored_times(&route.depth.authored, transport, &mut knots)?;
        for interval in route.active_intervals.iter().flatten() {
            boundary(&mut knots, interval.start_seconds);
            boundary(&mut knots, interval.end_seconds);
        }
    }
    for source in &project.source_bindings {
        match &source.provider {
            SourceProvider::Authored { value } => authored_times(value, transport, &mut knots)?,
            SourceProvider::AudioRms { automation, .. } => {
                for control in automation.values() {
                    authored_times(&control.authored, transport, &mut knots)?;
                }
            }
            SourceProvider::AudioRhythm { .. } => (),
        }
    }
    if let Some(path) = &project.instrument.c_path {
        for node in &path.nodes {
            knots.push(seconds(transport, path.time_coordinate, node.time)?);
        }
    }
    if let Some(path) = &project.instrument.scale_twist_path {
        for node in &path.nodes {
            knots.push(seconds(transport, path.time_coordinate, node.time)?);
        }
    }
    for change in &project.transport.tempo_changes {
        knots.push(transport.quarter_notes_to_seconds(change.quarter_notes)?);
    }
    for event in &camera.events {
        boundary(&mut knots, event.time_seconds);
        boundary(&mut knots, event.time_seconds + event.transition_seconds);
    }
    knots.extend_from_slice(audio_observation_times);
    knots.retain(|time| time.is_finite());
    knots.sort_by(f64::total_cmp);
    knots.dedup();

    // Prepare the bounded plan before evaluating it. Never coarsen the grid
    // silently to fit the budget. A shorter planned latch remains authorable.
    let mut plans = Vec::new();
    let mut count = 0;
    let mut max_gap: f64 = 0.0;
    for interval in &intervals {
        let steps = ((interval.end_seconds - interval.start_seconds) / MAX_STEP_SECONDS).ceil();
        if !steps.is_finite() || steps > MAX_SAMPLES as f64 {
            return Err("landmark path check exceeds 250000 samples; choose a shorter tracking interval".into());
        }
        let steps = (steps as usize).max(1);
        let first = knots.partition_point(|time| *time < interval.start_seconds);
        let last = knots.partition_point(|time| *time <= interval.end_seconds);
        let mut times = Vec::with_capacity(steps + 1 + last - first);
        times.push(interval.start_seconds);
        for i in 1..steps {
            times.push(interval.start_seconds + (interval.end_seconds - interval.start_seconds) * (i as f64 / steps as f64));
        }
        times.push(interval.end_seconds);
        times.extend_from_slice(&knots[first..last]);
        times.sort_by(f64::total_cmp);
        times.dedup();
        count += times.len();
        if count > MAX_SAMPLES {
            return Err("landmark path check exceeds 250000 samples; choose a shorter tracking interval".into());
        }
        for pair in times.windows(2) {
            max_gap = max_gap.max(pair[1] - pair[0]);
        }
        plans.push(times);
    }
    for time in plans.into_iter().flatten() {
        evaluate(time).map_err(|error| format!("inverse landmark path check failed at {time:.9} s: {error}"))?;
    }
    Ok(Some(Report {
        method: "sampled",
        start_seconds: intervals[0].start_seconds,
        end_seconds: intervals.last().unwrap().end_seconds,
        intervals,
        sample_count: count,
        max_gap_seconds: max_gap,
    }))
}
