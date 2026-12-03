use std::collections::BTreeMap;

use runtime_core::choreography_routing::{
    Authored, Bounds, Clock, Depth, Interpolation, Key, Port, Provenance, Route, Semantic,
    Source, Unit,
};
use runtime_core::project::{Asset, Band, CompiledProject, Project, SourceBinding, SourceProvider};
use runtime_core::project_inverse_landmark::{catalog, InverseBranch};
use runtime_core::project_landmark_camera::{Landmark, LandmarkCamera, Reference, ReferenceEvent};
use runtime_core::project_landmark_validation::{validate, Interval, MAX_SAMPLES, MAX_STEP_SECONDS};
use runtime_core::project_spline::{EndpointContinuation, JetNode, Spline, SplineCoordinate};
use runtime_core::project_transport::AutomationClock;

fn inverse(project: &Project) -> InverseBranch {
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let frame = compiled.evaluate(0.0, &BTreeMap::new()).unwrap();
    let c = [frame.parameters["julia.seed_real"], frame.parameters["julia.seed_imag"]];
    catalog(c, [0.0, 0.0], 1.35, 0.0, 1000, 500).unwrap().candidates[0].branch
}

fn event(id: &str, time: f64, target: Reference) -> ReferenceEvent {
    ReferenceEvent { id: id.into(), time_seconds: time, transition_seconds: 0.5, target }
}

fn tracking_project(duration: f64) -> Project {
    let mut project = Project::new("validation", "Inverse path validation", duration).unwrap();
    let branch = inverse(&project);
    let mut camera = LandmarkCamera::default();
    camera.insert(event("latch", 0.0, Reference::InverseBranch { branch }), duration).unwrap();
    project.landmark_camera = Some(camera);
    project
}

fn envelope(id: &str, values: &[(f64, f64)]) -> Authored {
    Authored::Envelope {
        interpolation: Interpolation::Septic,
        keys: values.iter().enumerate().map(|(index, &(time, value))| Key {
            id: format!("{id}-{index}"), time, value,
        }).collect(),
        fallback: None,
    }
}

#[test]
fn samples_include_the_outgoing_transition_but_skip_released_gaps() {
    let mut project = Project::new("gaps", "Separated latches", 10.0).unwrap();
    let branch = inverse(&project);
    let tracked = Reference::InverseBranch { branch };
    let fixed = Reference::Fixed { offset: branch.sample(branch.initial_c).unwrap().position };
    let mut camera = LandmarkCamera::default();
    for change in [event("first", 1.0, tracked), event("release-first", 3.0, fixed),
        event("second", 5.0, tracked), event("release-second", 7.0, fixed)] {
        camera.insert(change, project.duration_seconds).unwrap();
    }
    project.landmark_camera = Some(camera);
    let compiled = CompiledProject::compile(project).unwrap();
    let mut visited = Vec::new();
    let report = validate(&compiled, 0.0, 10.0, &[], |time| {
        visited.push(time);
        compiled.evaluate(time, &BTreeMap::new()).map(|_| ())
    }).unwrap().unwrap();
    assert_eq!(report.method, "sampled");
    assert_eq!(report.intervals, vec![
        Interval { start_seconds: 1.0, end_seconds: 3.5 },
        Interval { start_seconds: 5.0, end_seconds: 7.5 },
    ]);
    assert_eq!((report.start_seconds, report.end_seconds), (1.0, 7.5));
    assert_eq!(report.sample_count, visited.len());
    assert!(visited.contains(&3.5_f64.next_down()) && visited.contains(&3.5));
    assert!(visited.contains(&7.5_f64.next_down()) && visited.contains(&7.5));
    assert!(visited.iter().all(|t| (1.0..=3.5).contains(t) || (5.0..=7.5).contains(t)));
    assert!(visited.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(report.max_gap_seconds <= MAX_STEP_SECONDS + 1e-12);
    // The two-second released gap must not be included in the gap diagnostic.
    assert!(report.max_gap_seconds < 0.01);

    let clipped = validate(&compiled, 2.0, 6.0, &[], |_| Ok(())).unwrap().unwrap();
    assert_eq!(clipped.intervals, vec![
        Interval { start_seconds: 2.0, end_seconds: 3.5 },
        Interval { start_seconds: 5.0, end_seconds: 6.0 },
    ]);
    assert!(validate(&compiled, 0.0, 0.5, &[], |_| panic!("before inverse latch")).unwrap().is_none());
    assert!(validate(&compiled, 3.5, 4.5, &[], |_| panic!("at the outgoing release end")).unwrap().is_none());
    assert!(validate(&compiled, 7.5, 7.5, &[], |_| panic!("at the final release end")).unwrap().is_none());
    assert!(validate(&compiled, 8.0, 9.0, &[], |_| panic!("after inverse release")).unwrap().is_none());
}

#[test]
fn ordinary_references_and_empty_tracks_do_no_sample_work() {
    let duration = MAX_SAMPLES as f64 * MAX_STEP_SECONDS + 1.0;
    let mut project = Project::new("ordinary", "Ordinary references", duration).unwrap();
    let empty = CompiledProject::compile(project.clone()).unwrap();
    assert!(validate(&empty, 0.0, duration, &[0.123], |_| panic!("no inverse track")).unwrap().is_none());
    let mut camera = LandmarkCamera::default();
    camera.insert(event("ordinary-latch", 0.0, Reference::Landmark {
        landmark: Landmark::MarkedFixedPoint,
    }), duration).unwrap();
    project.landmark_camera = Some(camera);
    let ordinary = CompiledProject::compile(project).unwrap();
    assert!(validate(&ordinary, 0.0, duration, &[], |_| panic!("ordinary landmark")).unwrap().is_none());
}

#[test]
fn the_budget_is_checked_before_any_evaluation_including_dense_audio_knots() {
    let duration = MAX_SAMPLES as f64 * MAX_STEP_SECONDS + 1.0;
    let long = CompiledProject::compile(tracking_project(duration)).unwrap();
    let error = validate(&long, 0.0, duration, &[], |_| panic!("over-budget evaluation")).unwrap_err();
    assert!(error.contains("exceeds 250000 samples"));

    let short = CompiledProject::compile(tracking_project(1.0)).unwrap();
    let observations: Vec<_> = (0..=MAX_SAMPLES).map(|i| i as f64 / MAX_SAMPLES as f64).collect();
    let error = validate(&short, 0.0, 1.0, &observations, |_| panic!("over-budget audio evaluation")).unwrap_err();
    assert!(error.contains("exceeds 250000 samples"));
}

#[test]
fn exact_observation_and_score_clock_knots_are_checked_once() {
    let mut project = tracking_project(2.0);
    let quarter_note = 1.234;
    let brightness = project.routing.parameters.iter_mut().find(|p| p.id == "color.brightness").unwrap();
    brightness.authored = Authored::Spline { spline: Spline {
        time_coordinate: AutomationClock::ScoreQuarterNotes,
        coordinate: SplineCoordinate::Linear,
        continuation: EndpointContinuation::Hold,
        nodes: vec![JetNode { id: "score-knot".into(), time: quarter_note, value: 0.4,
            velocity: 0.0, acceleration: 0.0, jerk: 0.0 }],
    }};
    let compiled = CompiledProject::compile(project).unwrap();
    let score_time = compiled.transport().quarter_notes_to_seconds(quarter_note).unwrap();
    let observation = 0.123456789;
    let mut visited = Vec::new();
    let report = validate(&compiled, 0.0, 2.0, &[observation, observation, -1.0, 3.0, f64::NAN], |time| {
        visited.push(time);
        compiled.evaluate(time, &BTreeMap::new()).map(|_| ())
    }).unwrap().unwrap();
    assert_eq!(visited.iter().filter(|&&t| t == observation).count(), 1);
    assert_eq!(visited.iter().filter(|&&t| t == score_time).count(), 1);
    assert_eq!(report.sample_count, visited.len());
    assert!(visited.iter().all(|time| time.is_finite() && (0.0..=2.0).contains(time)));
}

#[test]
fn an_invalid_landmark_between_valid_endpoints_rejects_at_the_known_interior_knot() {
    let c = [-0.745, 0.186];
    let mut project = Project::new("interior", "Invalid interior", 2.0).unwrap();
    project.instrument.c_path = None;
    project.instrument.scale_twist_path = None;
    project.routing.parameters = runtime_core::project_registry::instrument_parameters(c);
    let branch = inverse(&project);
    let mut camera = LandmarkCamera::default();
    camera.insert(event("latch", 0.0, Reference::InverseBranch { branch }), 2.0).unwrap();
    project.landmark_camera = Some(camera);
    project.routing.parameters.iter_mut().find(|p| p.id == "julia.seed_real").unwrap().authored =
        envelope("c-pulse", &[(0.0, c[0]), (1.001, c[0]), (1.00105, 0.25), (1.0011, c[0]), (2.0, c[0])]);
    let compiled = CompiledProject::compile(project).unwrap();
    assert!(compiled.evaluate(0.0, &BTreeMap::new()).is_ok());
    assert!(compiled.evaluate(2.0, &BTreeMap::new()).is_ok());
    let mut last = 0.0;
    let error = validate(&compiled, 0.0, 2.0, &[], |time| {
        last = time;
        compiled.evaluate(time, &BTreeMap::new()).map(|_| ())
    }).unwrap_err();
    assert_eq!(last, 1.00105);
    assert!(error.contains("failed at 1.001050000 s"), "{error}");
}

#[test]
fn a_sub_grid_route_depth_window_cannot_hide_an_unprepared_source() {
    let mut project = tracking_project(2.0);
    project.assets.push(Asset {
        id: "song".into(), name: "song.wav".into(), media_type: "audio/wav".into(),
        sha256: "a".repeat(64), byte_length: 4096, location: Some("media/song.wav".into()),
    });
    project.routing.sources.push(Source {
        id: "rms".into(), label: "RMS".into(),
        port: Port::Control { semantic: Semantic::NormalizedLevel, unit: Unit::NormalizedAmplitude,
            bounds: Bounds { min: 0.0, max: 1.0 } },
        clock: Clock::SongSeconds, provenance: Provenance::Unknown,
    });
    project.source_bindings.push(SourceBinding {
        source_id: "rms".into(), provider: SourceProvider::AudioRms {
            asset_id: "song".into(), band: Band::Low, low_hz: 180.0, high_hz: 1600.0,
            rms_window_seconds: 0.045, normalization_gain: 1.0, automation: BTreeMap::new(),
        },
    });
    project.routing.routes.push(Route {
        id: "rms-scale".into(), label: "Scale Drive".into(), source_id: "rms".into(),
        parameter_id: "julia.scale".into(), weight_source_id: None, bypassed: false,
        active_intervals: None, edit_policy: None,
        depth: Depth {
            parameter_id: "rms-scale.depth".into(), label: "Depth".into(), unit: Unit::Unitless,
            bounds: Bounds { min: 0.0, max: 0.1 },
            authored: envelope("depth-pulse", &[(0.0, 0.0), (1.001, 0.0), (1.00105, 0.05), (1.0011, 0.0), (2.0, 0.0)]),
        },
    });
    let compiled = CompiledProject::compile(project).unwrap();
    assert!(compiled.evaluate(0.0, &BTreeMap::new()).is_ok());
    assert!(compiled.evaluate(2.0, &BTreeMap::new()).is_ok());
    let error = validate(&compiled, 0.0, 2.0, &[], |time|
        compiled.evaluate(time, &BTreeMap::new()).map(|_| ())
    ).unwrap_err();
    assert!(error.contains("failed at 1.001050000 s"), "{error}");
    assert!(error.contains("active missing or invalid source"), "{error}");
}
