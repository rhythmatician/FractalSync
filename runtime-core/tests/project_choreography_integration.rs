//! Acceptance checks for the native sensitivity choreography workflow.
//! These exercise document compilation and the executed path, not just the
//! presence of a parameter in the editor registry.
use std::collections::BTreeMap;

use runtime_core::choreography_routing::{
    Authored, Bounds, Clock, Composition, Coordinate, Depth, Interpolation, Key, Port, Provenance,
    Route, Semantic, SignalSample, Source, Unit,
};
use runtime_core::project::{
    parse_json, parse_value, Asset, Band, CompiledProject, Project, SourceBinding, SourceProvider,
};
use runtime_core::project_inverse_landmark::catalog;
use runtime_core::project_landmark_atlas::MovingBranch;
use runtime_core::project_landmark_camera::{LandmarkCamera, Reference, ReferenceEvent};
use runtime_core::project_landmark_path::NativeAtlasCache;
use runtime_core::project_map_authoring::{edit, HandleSide, MapEdit};
use runtime_core::project_map_path::{MapControlPoint, MapNode, MapPath};
use runtime_core::project_registry::MapComponent;
use runtime_core::project_scale_twist_path::ScaleTwistPath;

const PERMEABILITY: &str = "map.shore_permeability";

fn envelope(id: &str, start: f64, end: f64) -> Authored {
    Authored::Envelope {
        interpolation: Interpolation::Septic,
        keys: vec![
            Key {
                id: format!("{id}.start"),
                time: 0.0,
                value: start,
            },
            Key {
                id: format!("{id}.end"),
                time: 4.0,
                value: end,
            },
        ],
        fallback: None,
    }
}

fn set_permeability(project: &mut Project, authored: Authored) {
    project
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == PERMEABILITY)
        .unwrap()
        .authored = authored;
}

fn phrase() -> Project {
    let mut project = Project::new("sensitivity-phrase", "Sensitivity phrase", 4.0).unwrap();
    let mut path = MapPath::constant_bezier([-1.85, 0.02]);
    path.geometry = project
        .instrument
        .scale_twist_path
        .as_ref()
        .unwrap()
        .geometry
        .clone();
    path.nodes[0].outgoing = Some(MapControlPoint {
        time: 0.4,
        c: path.nodes[0].c,
    });
    path.nodes.push(MapNode {
        id: "phrase.middle".into(),
        time: 2.0,
        c: [-1.75, 0.02],
        jets: None,
        incoming: Some(MapControlPoint {
            time: 1.5,
            c: [-1.75, 0.02],
        }),
        outgoing: Some(MapControlPoint {
            time: 2.5,
            c: [-1.75, 0.02],
        }),
    });
    path.nodes.push(MapNode {
        id: "phrase.end".into(),
        time: 4.0,
        c: [-1.65, 0.02],
        jets: None,
        incoming: Some(MapControlPoint {
            time: 3.5,
            c: [-1.65, 0.02],
        }),
        outgoing: None,
    });
    project.instrument.scale_twist_path = Some(ScaleTwistPath::from_map_path(&path).unwrap());
    project
}

fn point(frame: &runtime_core::project::ProjectFrame) -> [f64; 2] {
    [
        frame.parameters["julia.seed_real"],
        frame.parameters["julia.seed_imag"],
    ]
}

#[test]
fn new_project_uses_sensitivity_and_one_coupled_scale_twist_path() {
    let project = Project::new("integrated-default", "Integrated choreography", 4.0).unwrap();
    assert_eq!(project.version, 7);
    assert!(project.instrument.c_path.is_none());
    let path = project.instrument.scale_twist_path.as_ref().unwrap();
    assert!(path.geometry.sensitivity_metric.is_some());
    let registry = project.registry();
    let floor = registry.iter().find(|p| p.id == PERMEABILITY).unwrap();
    assert_eq!(floor.unit, Unit::Unitless);
    assert_eq!(floor.edit_coordinate, Coordinate::NaturalLog);
    assert_eq!(floor.composition, Composition::MultiplyOnePlus);
    assert!(floor.automation_eligible && floor.modulation_eligible);
    assert!(registry.iter().any(|p| p.id == "julia.scale"));
    assert!(registry.iter().any(|p| p.id == "julia.twist"));
    assert!(!registry
        .iter()
        .any(|p| matches!(p.id.as_str(), "julia.seed_real" | "julia.seed_imag")));
    assert!(project.authored_control("julia.scale").is_err());
    assert!(project.authored_control("julia.twist").is_err());
    assert_eq!(parse_json(&project.to_json().unwrap()).unwrap(), project);
}

#[test]
fn v5_scale_twist_load_preserves_geometry_and_saved_routing() {
    let original: serde_json::Value = serde_json::from_str(include_str!(
        "../../examples/native-scale-twist-project.fractalsync"
    ))
    .unwrap();
    assert_eq!(original["version"], 5);
    let project = parse_value(original.clone()).unwrap();
    assert_eq!(project.version, 7);
    let saved_instrument =
        serde_json::from_value::<runtime_core::project::Instrument>(original["instrument"].clone())
            .unwrap();
    let saved_routing = serde_json::from_value::<runtime_core::choreography_routing::Document>(
        original["routing"].clone(),
    )
    .unwrap();
    assert_eq!(project.instrument, saved_instrument);
    assert_eq!(project.routing, saved_routing);
    assert!(project
        .instrument
        .scale_twist_path
        .as_ref()
        .unwrap()
        .geometry
        .sensitivity_metric
        .is_none());
    assert!(!project
        .routing
        .parameters
        .iter()
        .any(|p| p.id == PERMEABILITY));
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let reloaded =
        CompiledProject::compile(parse_json(&project.to_json().unwrap()).unwrap()).unwrap();
    for time in [0.0, 1.375, 3.999, 6.25, 8.0] {
        assert_eq!(
            compiled.evaluate(time, &BTreeMap::new()).unwrap(),
            reloaded.evaluate(time, &BTreeMap::new()).unwrap()
        );
    }
}

#[test]
fn native_scale_twist_authoring_can_cross_minus_two_and_hold_far_outside() {
    let mut project = Project::new("shore-crossing", "Shore crossing", 4.0).unwrap();
    let mut path = MapPath::constant_bezier([-1.95, 0.0]);
    path.geometry = project
        .instrument
        .scale_twist_path
        .as_ref()
        .unwrap()
        .geometry
        .clone();
    path.nodes[0].outgoing = Some(MapControlPoint {
        time: 0.8,
        c: [-1.95, 0.0],
    });
    path.nodes.push(MapNode {
        id: "crossing.end".into(),
        time: 4.0,
        c: [-2.05, 0.0],
        jets: None,
        incoming: Some(MapControlPoint {
            time: 3.2,
            c: [-2.05, 0.0],
        }),
        outgoing: None,
    });
    project.instrument.scale_twist_path = Some(ScaleTwistPath::from_map_path(&path).unwrap());
    set_permeability(&mut project, envelope("crossing.permeability", 0.25, 1.0));
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    assert!(compiled.authored_c(0.0).unwrap()[0] > -2.0);
    assert!(compiled.authored_c(4.0).unwrap()[0] < -2.0);
    for time in [0.0, 0.83, 1.7, 2.35, 3.29, 4.0] {
        let c = compiled.authored_c(time).unwrap();
        assert!(c.into_iter().all(f64::is_finite));
        assert!(c[1].abs() < 1e-10);
    }
    let mut outside = Project::new("far-outside", "Far outside", 1.0).unwrap();
    outside.instrument.scale_twist_path.as_mut().unwrap().nodes[0].scale_twist =
        runtime_core::project_scale_twist::to_coordinates([-10.0, 0.0]).unwrap();
    let far = CompiledProject::compile(outside)
        .unwrap()
        .authored_c(0.5)
        .unwrap();
    assert!((far[0] + 10.0).abs() < 1e-12 && far[1].abs() < 1e-12);
}

#[test]
fn authored_permeability_changes_motion_and_keeps_anchor_jets_and_cache_identity() {
    let mut project = phrase();
    let baseline = CompiledProject::compile(project.clone()).unwrap();
    set_permeability(&mut project, envelope("permeability", 0.25, 2.0));
    let dynamic = CompiledProject::compile_reusing(project.clone(), Some(&baseline)).unwrap();
    let reused = CompiledProject::compile_reusing(project.clone(), Some(&dynamic)).unwrap();
    assert!(dynamic
        .map_path()
        .unwrap()
        .diagnostics()
        .iter()
        .all(|d| !d.reused));
    assert!(reused
        .map_path()
        .unwrap()
        .diagnostics()
        .iter()
        .all(|d| d.reused));
    let delta = [0.75, 1.25, 2.75, 3.25]
        .into_iter()
        .map(|t| {
            let a = baseline.authored_c(t).unwrap();
            let b = dynamic.authored_c(t).unwrap();
            (a[0] - b[0]).hypot(a[1] - b[1])
        })
        .fold(0.0_f64, f64::max);
    assert!(
        delta > 1e-5,
        "permeability must change executed motion, delta={delta}"
    );
    for node in project.instrument.map_path().unwrap().unwrap().nodes {
        assert_eq!(dynamic.authored_c(node.time).unwrap(), node.c);
        let jet = dynamic
            .map_path()
            .unwrap()
            .coordinate_jet(node.time)
            .unwrap();
        // Collapsed handles specify zero tangent velocity. The shared
        // control-polygon compiler still determines acceleration and jerk.
        assert!(
            jet.iter().all(|axis| axis[1].abs() < 1e-9),
            "collapsed handle velocity at {}: {jet:?}",
            node.id
        );
    }
    let at = dynamic.map_path().unwrap().coordinate_jet(2.0).unwrap();
    for t in [2.0 - 1e-7, 2.0 + 1e-7] {
        let near = dynamic.map_path().unwrap().coordinate_jet(t).unwrap();
        for axis in 0..2 {
            for order in 0..4 {
                assert!(
                    (near[axis][order] - at[axis][order]).abs() < 5e-4,
                    "C3 join, axis={axis} derivative={order} t={t}: {near:?} vs {at:?}"
                );
            }
        }
    }
    for t in [0.0, 0.271, 1.139, 2.0, 3.833, 4.0] {
        assert_eq!(
            dynamic.evaluate(t, &BTreeMap::new()).unwrap(),
            reused.evaluate(t, &BTreeMap::new()).unwrap()
        );
    }
}

#[test]
fn routed_permeability_uses_the_same_resolved_control_and_deterministic_motion() {
    let mut project = phrase();
    let baseline = CompiledProject::compile(project.clone()).unwrap();
    project.routing.sources.push(Source {
        id: "permeability-source".into(),
        label: "Permeability source".into(),
        clock: Clock::SongSeconds,
        port: Port::Control {
            semantic: Semantic::NormalizedLevel,
            unit: Unit::NormalizedAmplitude,
            bounds: Bounds { min: 0.0, max: 1.0 },
        },
        provenance: Provenance::Unknown,
    });
    project.source_bindings.push(SourceBinding {
        source_id: "permeability-source".into(),
        provider: SourceProvider::Authored {
            value: envelope("floor-source", 0.0, 1.0),
        },
    });
    project.routing.routes.push(Route {
        id: "permeability-route".into(),
        label: "Permeability route".into(),
        source_id: "permeability-source".into(),
        parameter_id: PERMEABILITY.into(),
        weight_source_id: None,
        depth: Depth {
            parameter_id: "permeability-route.depth".into(),
            label: "Depth".into(),
            unit: Unit::Unitless,
            bounds: Bounds { min: 0.0, max: 2.0 },
            authored: Authored::Constant { value: 2.0 },
        },
        bypassed: false,
        active_intervals: None,
        edit_policy: None,
    });
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let frame = compiled.evaluate(3.0, &BTreeMap::new()).unwrap();
    assert_eq!(frame.parameter_stacks[PERMEABILITY].layers.len(), 1);
    assert!(frame.parameters[PERMEABILITY] > frame.authored[PERMEABILITY]);
    let a = point(&frame);
    let b = baseline.authored_c(3.0).unwrap();
    assert!((a[0] - b[0]).hypot(a[1] - b[1]) > 1e-5);
    let reopened =
        CompiledProject::compile(parse_json(&project.to_json().unwrap()).unwrap()).unwrap();
    for t in [3.0, 0.25, 4.0, 1.375, 3.0] {
        assert_eq!(
            compiled.evaluate(t, &BTreeMap::new()).unwrap(),
            reopened.evaluate(t, &BTreeMap::new()).unwrap()
        );
    }
    project.routing.routes[0].bypassed = true;
    let bypassed = CompiledProject::compile(project).unwrap();
    for t in [0.25, 1.25, 2.75, 3.75] {
        assert_eq!(
            baseline.authored_c(t).unwrap(),
            bypassed.authored_c(t).unwrap()
        );
    }
}

#[test]
fn moving_point_of_interest_follows_the_dynamic_path_after_save_and_seek() {
    let mut project = phrase();
    set_permeability(&mut project, envelope("poi-permeability", 0.25, 2.0));
    let untracked = CompiledProject::compile(project.clone()).unwrap();
    let start = untracked.authored_c(0.0).unwrap();
    let branch = MovingBranch::from_inverse(
        catalog(start, [0.0; 2], 1.35, 0.0, 1000, 500)
            .unwrap()
            .candidates[0]
            .branch,
    )
    .unwrap();
    let mut camera = LandmarkCamera::default();
    camera
        .insert(
            ReferenceEvent {
                id: "phrase.poi".into(),
                time_seconds: 0.0,
                transition_seconds: 0.25,
                target: Reference::MovingInverse { branch },
            },
            project.duration_seconds,
        )
        .unwrap();
    project.landmark_camera = Some(camera);
    let compiled =
        CompiledProject::compile(parse_json(&project.to_json().unwrap()).unwrap()).unwrap();
    let mut cache = NativeAtlasCache::default();
    let frame = cache.evaluate(&compiled, 3.25, &[]).unwrap();
    assert_eq!(point(&frame), untracked.authored_c(3.25).unwrap());
    assert!(frame.camera_tracking.is_some());
    cache.evaluate(&compiled, 4.0, &[]).unwrap();
    cache.evaluate(&compiled, 0.0, &[]).unwrap();
    assert_eq!(cache.evaluate(&compiled, 3.25, &[]).unwrap(), frame);
    cache.clear();
    assert_eq!(cache.evaluate(&compiled, 3.25, &[]).unwrap(), frame);
}

#[test]
fn prepared_audio_drives_geometry_and_stale_or_conflicting_samples_are_rejected() {
    let mut project = phrase();
    let provider = SourceProvider::AudioRms {
        asset_id: "audio.asset".into(),
        band: Band::Low,
        low_hz: 180.0,
        high_hz: 1600.0,
        rms_window_seconds: 0.05,
        normalization_gain: 4.0,
        automation: BTreeMap::new(),
    };
    project.assets.push(Asset {
        id: "audio.asset".into(),
        name: "Permeability fixture".into(),
        media_type: "audio/wav".into(),
        sha256: "0".repeat(64),
        byte_length: 128_000,
        location: None,
    });
    project.routing.sources.push(Source {
        id: "audio.floor".into(),
        label: "Audio floor".into(),
        clock: Clock::SongSeconds,
        port: Port::Control {
            semantic: Semantic::NormalizedLevel,
            unit: Unit::NormalizedAmplitude,
            bounds: Bounds { min: 0.0, max: 1.0 },
        },
        provenance: Provenance::Unknown,
    });
    project.source_bindings.push(SourceBinding {
        source_id: "audio.floor".into(),
        provider: provider.clone(),
    });
    project.routing.routes.push(Route {
        id: "audio.permeability".into(),
        label: "Audio permeability".into(),
        source_id: "audio.floor".into(),
        parameter_id: PERMEABILITY.into(),
        weight_source_id: None,
        depth: Depth {
            parameter_id: "audio.permeability.depth".into(),
            label: "Depth".into(),
            unit: Unit::Unitless,
            bounds: Bounds { min: 0.0, max: 2.0 },
            authored: Authored::Constant { value: 2.0 },
        },
        bypassed: false,
        active_intervals: None,
        edit_policy: None,
    });
    let pending = CompiledProject::compile(project.clone()).unwrap();
    assert_eq!(
        pending.missing_planning_audio(),
        &["audio.floor".to_string()]
    );
    assert!(pending.authored_c(1.25).is_ok());
    assert!(pending.evaluate(1.25, &BTreeMap::new()).is_err());
    let pcm: Vec<f32> = (0..32_000)
        .map(|i| {
            let t = i as f64 / 8_000.0;
            ((0.05 + 0.05 * t) * (std::f64::consts::TAU * 90.0 * t).sin()) as f32
        })
        .collect();
    let prepared = runtime_core::project_audio::prepare(&pcm, 8_000, &provider).unwrap();
    let ready = CompiledProject::compile_reusing_with_audio(
        project.clone(),
        Some(&pending),
        &[("audio.floor", &prepared)],
    )
    .unwrap();
    assert!(ready.missing_planning_audio().is_empty());
    let frame = ready.evaluate(3.0, &BTreeMap::new()).unwrap();
    let sample = prepared.evaluate(3.0);
    assert_eq!(frame.sources["audio.floor"], sample);
    assert_eq!(
        ready
            .evaluate(3.0, &BTreeMap::from([("audio.floor".into(), sample)]))
            .unwrap(),
        frame
    );
    assert!(ready
        .evaluate(
            3.0,
            &BTreeMap::from([("audio.floor".into(), SignalSample::Silent)])
        )
        .is_err());
    assert!(frame.parameters[PERMEABILITY] > frame.authored[PERMEABILITY]);
    let p = pending.authored_c(3.0).unwrap();
    let c = point(&frame);
    assert!((p[0] - c[0]).hypot(p[1] - c[1]) > 1e-5);

    // An unrelated document edit keeps the exact prepared source and path;
    // changing the source recipe makes it pending again.
    let mut renamed = project.clone();
    renamed.title = "Renamed audio phrase".into();
    let retained = CompiledProject::compile_reusing(renamed, Some(&ready)).unwrap();
    assert!(retained.missing_planning_audio().is_empty());
    assert_eq!(retained.evaluate(3.0, &BTreeMap::new()).unwrap(), frame);
    let SourceProvider::AudioRms {
        normalization_gain, ..
    } = &mut project.source_bindings[0].provider
    else {
        unreachable!()
    };
    *normalization_gain = 8.0;
    let stale = CompiledProject::compile_reusing(project, Some(&ready)).unwrap();
    assert_eq!(stale.missing_planning_audio(), &["audio.floor".to_string()]);
    assert!(stale.evaluate(3.0, &BTreeMap::new()).is_err());

    // Replacing prepared media must invalidate geometry, even when its source
    // ID and document fields are unchanged.
    let silent =
        runtime_core::project_audio::prepare(&vec![0.0; 32_000], 8_000, &provider).unwrap();
    let replacement = CompiledProject::compile_reusing_with_audio(
        ready.project().clone(),
        Some(&ready),
        &[("audio.floor", &silent)],
    )
    .unwrap();
    assert!(replacement
        .map_path()
        .unwrap()
        .diagnostics()
        .iter()
        .all(|d| !d.reused));
    let quiet = replacement.evaluate(3.0, &BTreeMap::new()).unwrap();
    assert_eq!(quiet.parameters[PERMEABILITY], quiet.authored[PERMEABILITY]);
    assert_ne!(point(&quiet), point(&frame));
}

#[test]
fn changing_permeability_recouples_nonzero_handles_and_saves_the_executed_path() {
    let initial = CompiledProject::compile(phrase()).unwrap();
    let controlled = edit(
        &initial,
        &MapEdit::Control {
            axis: MapComponent::Scale,
            node_id: "phrase.middle".into(),
            side: HandleSide::Outgoing,
            time_seconds: Some(2.5),
            physical_value: None,
            c: Some([-1.72, 0.025]),
        },
    )
    .unwrap();
    let before = controlled
        .project()
        .instrument
        .scale_twist_path
        .as_ref()
        .unwrap()
        .clone();
    let mut document = controlled.project().clone();
    set_permeability(&mut document, envelope("handle.permeability", 0.5, 4.0));
    let changed = CompiledProject::compile_reusing(document, Some(&controlled)).unwrap();
    let after = changed
        .project()
        .instrument
        .scale_twist_path
        .as_ref()
        .unwrap();
    for (a, b) in before.nodes.iter().zip(&after.nodes) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.time, b.time);
        assert_eq!(a.scale_twist, b.scale_twist);
        assert_eq!(a.outgoing, b.outgoing);
    }
    assert_ne!(before.nodes[1].incoming, after.nodes[1].incoming);
    let map = changed.project().instrument.map_path().unwrap().unwrap();
    let node = &map.nodes[1];
    let incoming = node.incoming.as_ref().unwrap();
    let outgoing = node.outgoing.as_ref().unwrap();
    let geometry = changed.planning_geometry_at(node.time).unwrap();
    let incoming_log =
        runtime_core::project_map_bezier::log_map(node.c, incoming.c, &geometry).unwrap();
    let outgoing_log =
        runtime_core::project_map_bezier::log_map(node.c, outgoing.c, &geometry).unwrap();
    for axis in 0..2 {
        assert!(
            (incoming_log[axis] / (incoming.time - node.time)
                - outgoing_log[axis] / (outgoing.time - node.time))
                .abs()
                < 1e-7
        );
    }
    let center = changed.map_path().unwrap().coordinate_jet(2.0).unwrap();
    assert!(center[0][1].hypot(center[1][1]) > 0.01);
    for t in [2.0 - 1e-7, 2.0 + 1e-7] {
        let near = changed.map_path().unwrap().coordinate_jet(t).unwrap();
        for axis in 0..2 {
            for order in 0..4 {
                assert!(
                    (near[axis][order] - center[axis][order]).abs() < 1e-4,
                    "shared derivative {order} at {t}: {near:?} vs {center:?}"
                );
            }
        }
    }
    let reopened =
        CompiledProject::compile(parse_json(&changed.project().to_json().unwrap()).unwrap())
            .unwrap();
    assert_eq!(reopened.project(), changed.project());
    for t in [0.0, 0.731, 1.273, 2.0, 3.531, 4.0] {
        assert_eq!(
            reopened.evaluate(t, &BTreeMap::new()).unwrap(),
            changed.evaluate(t, &BTreeMap::new()).unwrap()
        );
    }
}

#[test]
fn sensitivity_adoption_is_explicit_persistent_and_does_not_reinterpret_legacy_drives() {
    let original = CompiledProject::compile(
        parse_json(include_str!(
            "../../examples/native-scale-twist-project.fractalsync"
        ))
        .unwrap(),
    )
    .unwrap();
    let snapshot = original.project().clone();
    let adopted = edit(
        &original,
        &MapEdit::AdoptSensitivity {
            axis: MapComponent::Scale,
        },
    )
    .unwrap();
    assert_eq!(original.project(), &snapshot);
    assert!(!snapshot.has_shore_permeability());
    assert!(adopted.project().has_shore_permeability());
    assert!(adopted
        .project()
        .instrument
        .scale_twist_path
        .as_ref()
        .unwrap()
        .geometry
        .sensitivity_metric
        .is_some());
    let before = snapshot.instrument.scale_twist_path.as_ref().unwrap();
    let after = adopted
        .project()
        .instrument
        .scale_twist_path
        .as_ref()
        .unwrap();
    for (a, b) in before.nodes.iter().zip(&after.nodes) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.time, b.time);
        assert_eq!(a.scale_twist, b.scale_twist);
        assert_eq!(a.outgoing, b.outgoing);
    }
    let repeated = edit(
        &adopted,
        &MapEdit::AdoptSensitivity {
            axis: MapComponent::Twist,
        },
    )
    .unwrap();
    assert_eq!(repeated.project(), adopted.project());
    let reopened =
        CompiledProject::compile(parse_json(&adopted.project().to_json().unwrap()).unwrap())
            .unwrap();
    for t in [0.0, 1.731, 3.273, 4.0, 6.531, 8.0] {
        assert_eq!(
            reopened.evaluate(t, &BTreeMap::new()).unwrap(),
            adopted.evaluate(t, &BTreeMap::new()).unwrap()
        );
    }
    let old_drive = CompiledProject::compile(
        parse_json(include_str!(
            "../../examples/native-map-handles-project.fractalsync"
        ))
        .unwrap(),
    )
    .unwrap();
    let old_snapshot = old_drive.project().clone();
    assert!(edit(
        &old_drive,
        &MapEdit::AdoptSensitivity {
            axis: MapComponent::Real
        }
    )
    .is_err());
    assert_eq!(old_drive.project(), &old_snapshot);
}

#[test]
fn adopting_an_existing_sensitivity_project_retains_its_saved_floor() {
    let mut document = phrase();
    document.routing.parameters.retain(|p| p.id != PERMEABILITY);
    document
        .instrument
        .scale_twist_path
        .as_mut()
        .unwrap()
        .geometry
        .sensitivity_metric
        .as_mut()
        .unwrap()
        .epsilon = 3.0;
    let mut value = serde_json::to_value(&document).unwrap();
    value["version"] = serde_json::json!(5);
    value["engine_version"] = serde_json::json!("fractalsync-project/5");
    let legacy = CompiledProject::compile(parse_value(value).unwrap()).unwrap();
    let adopted = edit(
        &legacy,
        &MapEdit::AdoptSensitivity {
            axis: MapComponent::Scale,
        },
    )
    .unwrap();
    assert_eq!(
        adopted
            .project()
            .instrument
            .scale_twist_path
            .as_ref()
            .unwrap()
            .geometry
            .sensitivity_metric
            .as_ref()
            .unwrap()
            .epsilon,
        3.0
    );
    for time in [0.0, 0.713, 1.279, 2.0, 3.217, 4.0] {
        assert_eq!(
            adopted.evaluate(time, &BTreeMap::new()).unwrap().parameters[PERMEABILITY],
            3.0
        );
        let before = legacy.authored_c(time).unwrap();
        let after = adopted.authored_c(time).unwrap();
        assert!((before[0] - after[0]).hypot(before[1] - after[1]) < 1e-12);
    }

    // An older explicit field may have a floor outside the new operator
    // control range. Adoption reports it rather than silently changing it.
    let mut unsupported = Project::new("unsupported-floor", "Fixed floor", 1.0).unwrap();
    unsupported
        .routing
        .parameters
        .retain(|p| p.id != PERMEABILITY);
    unsupported
        .instrument
        .scale_twist_path
        .as_mut()
        .unwrap()
        .geometry
        .sensitivity_metric
        .as_mut()
        .unwrap()
        .epsilon = 0.0001;
    let unsupported = CompiledProject::compile(unsupported).unwrap();
    let snapshot = unsupported.project().clone();
    let error = edit(
        &unsupported,
        &MapEdit::AdoptSensitivity {
            axis: MapComponent::Scale,
        },
    )
    .unwrap_err();
    assert!(error.contains("saved sensitivity floor"), "{error}");
    assert_eq!(unsupported.project(), &snapshot);
}

#[test]
fn dynamic_dense_tails_preserve_saved_jets_and_enclose_the_executed_curve() {
    use runtime_core::distance_field::{global_test_mutex, load_builtin_distance_field};
    use runtime_core::project_map_path::{CompiledMapPath, MapJets, PlanningSensitivitySchedule};
    use runtime_core::project_map_spline::covariant_to_coordinate_at;
    use std::sync::Arc;

    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let mut path = MapPath::constant_free([-1.8, 0.1]);
    path.geometry = phrase().instrument.scale_twist_path.unwrap().geometry;
    path.nodes[0].time = 1.0;
    let saved_jets = MapJets {
        velocity: [0.02, 0.01],
        acceleration: [0.003, -0.002],
        jerk: [-0.001, 0.002],
    };
    path.nodes[0].jets = Some(saved_jets);
    // Both finite tails contain a short event, including the integration run
    // backward from the saved node to the start of the project.
    let events = [(0.61, 0.65), (1.31, 1.35)];
    let schedule = PlanningSensitivitySchedule::new(
        "independent-dense-tail-check/1".into(),
        Arc::new(move |time| {
            for (start, end) in events {
                if time > start && time < end {
                    let x = (time - start) / (end - start);
                    return Ok([
                        0.5 + 256.0 * x.powi(4) * (1.0 - x).powi(4),
                        1024.0 * x.powi(3) * (1.0 - x).powi(3) * (1.0 - 2.0 * x) / (end - start),
                    ]);
                }
            }
            Ok([0.5, 0.0])
        }),
    )
    .unwrap()
    .with_breakpoints(events.into_iter().flat_map(|(a, b)| [a, b]).collect())
    .unwrap();
    let compiled =
        CompiledMapPath::compile_reusing_with_sensitivity(&path, 2.0, None, Some(&schedule))
            .unwrap();
    let expected = covariant_to_coordinate_at(
        path.nodes[0].c,
        saved_jets,
        &path.geometry,
        Some(&schedule),
        1.0,
    )
    .unwrap();
    assert_eq!(compiled.coordinate_jet(1.0).unwrap(), expected);
    assert_eq!(compiled.diagnostics().len(), 2);
    assert!(compiled.diagnostics().iter().all(|d| d.steps > 0));

    // Input joins and their midpoints exercise boundaries of the local
    // polynomials. Position agreement allows only a few representable ULPs;
    // exact saved-node evaluation still returns the canonical shared jet.
    for time in [0.61_f64, 0.63, 0.65, 1.0, 1.31, 1.33, 1.35] {
        let at = compiled.coordinate_jet(time).unwrap();
        for adjacent in [time.next_down(), time.next_up()] {
            let near = compiled.coordinate_jet(adjacent).unwrap();
            for axis in 0..2 {
                assert!(
                    (near[axis][0] - at[axis][0]).abs()
                        <= 8.0 * f64::EPSILON * at[axis][0].abs().max(1.0),
                    "position seam at {time}: {near:?} versus {at:?}"
                );
                for order in 1..4 {
                    assert!(
                        (near[axis][order] - at[axis][order]).abs()
                            <= 2e-10 * at[axis][order].abs().max(1.0),
                        "derivative seam at {time}, order {order}: {near:?} versus {at:?}"
                    );
                }
            }
        }
    }

    for time in [0.6141, 0.6247, 0.6467, 1.3141, 1.3247, 1.3467] {
        let at = compiled.coordinate_jet(time).unwrap();
        let before = compiled.coordinate_jet(time - 1e-6).unwrap();
        let after = compiled.coordinate_jet(time + 1e-6).unwrap();
        for axis in 0..2 {
            for order in 0..3 {
                let numerical = (after[axis][order] - before[axis][order]) / 2e-6;
                assert!(
                    (numerical - at[axis][order + 1]).abs() < 2e-5,
                    "tail derivative at {time}, axis {axis}, order {order}"
                );
            }
        }
    }

    let hulls = compiled.coordinate_hulls();
    let speed = compiled.maximum_coordinate_speed().unwrap();
    assert!(speed.is_finite() && speed > 0.0);
    assert!(hulls.iter().all(|h| h[0][1] < 0.0));
    for index in 0..=2_000 {
        let jet = compiled.coordinate_jet(index as f64 / 1_000.0).unwrap();
        assert!(hulls.iter().any(|h| {
            (0..2).all(|axis| jet[axis][0] >= h[axis][0] && jet[axis][0] <= h[axis][1])
        }));
        assert!(jet[0][1].hypot(jet[1][1]) <= speed * (1.0 + 1e-12));
    }
}

#[test]
fn permeability_supports_its_exact_physical_bounds_without_neutral_roundtrip_drift() {
    for value in [0.001, 3.0, 100.0] {
        let mut project = Project::new("floor.bound", "Physical floor bound", 2.0).unwrap();
        set_permeability(&mut project, Authored::Constant { value });
        let compiled = CompiledProject::compile(project).unwrap();
        let frame = compiled.evaluate(1.0, &BTreeMap::new()).unwrap();
        assert_eq!(frame.parameters[PERMEABILITY], value);
        assert_eq!(
            compiled
                .sensitivity_schedule()
                .unwrap()
                .sample(1.0)
                .unwrap(),
            [value, 0.0]
        );
    }
}
