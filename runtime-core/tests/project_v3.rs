#[path = "support/legacy_map.rs"]
mod legacy_map;
use legacy_map::legacy_map_project;

use std::collections::BTreeMap;

use runtime_core::choreography_routing::{
    Authored, Bounds, Clock, Depth, Interpolation, Key, Port, Provenance, Route, Semantic,
    SignalSample, Source, Unit,
};
use runtime_core::project::{
    parse_json, parse_value, Asset, Band, CompiledProject, Project, SourceBinding, SourceProvider,
    ENGINE_VERSION, VERSION,
};
use runtime_core::project_map_authoring::{edit, project_nodes, MapEdit, ProjectedEdit};
use runtime_core::project_map_drive::{resolve, DriveAxis, DriveSample};
use runtime_core::project_map_path::MapNode;
use runtime_core::project_registry::{instrument_parameters, MapComponent, ParameterTarget};
use runtime_core::project_spline::{EndpointContinuation, JetNode, Spline, SplineCoordinate};
use runtime_core::project_transport::AutomationClock;
use serde_json::json;

fn source(id: &str) -> Source {
    Source {
        id: id.into(),
        label: id.into(),
        port: Port::Control {
            semantic: Semantic::NormalizedLevel,
            unit: Unit::NormalizedAmplitude,
            bounds: Bounds { min: 0.0, max: 1.0 },
        },
        clock: Clock::SongSeconds,
        provenance: Provenance::Unknown,
    }
}

fn authored_source(project: &mut Project, id: &str, value: f64) {
    project.routing.sources.push(source(id));
    project.source_bindings.push(SourceBinding {
        source_id: id.into(),
        provider: SourceProvider::Authored {
            value: Authored::Constant { value },
        },
    });
}

fn audio_source(project: &mut Project, id: &str, band: Band) {
    project.routing.sources.push(source(id));
    project.source_bindings.push(SourceBinding {
        source_id: id.into(),
        provider: SourceProvider::AudioRms {
            asset_id: "recording".into(),
            band,
            low_hz: 180.0,
            high_hz: 1600.0,
            rms_window_seconds: 0.045,
            normalization_gain: 2.0,
            automation: BTreeMap::new(),
        },
    });
}

fn route(id: &str, source_id: &str, destination: &str, depth: f64) -> Route {
    Route {
        id: id.into(),
        label: id.into(),
        source_id: source_id.into(),
        parameter_id: destination.into(),
        weight_source_id: None,
        depth: Depth {
            parameter_id: format!("{id}.depth"),
            label: "Depth".into(),
            unit: Unit::ComplexCoordinate,
            bounds: Bounds {
                min: -0.1,
                max: 0.1,
            },
            authored: Authored::Constant { value: depth },
        },
        bypassed: false,
        active_intervals: None,
        edit_policy: None,
    }
}

fn add_asset(project: &mut Project) {
    project.assets.push(Asset {
        id: "recording".into(),
        name: "recording.wav".into(),
        media_type: "audio/wav".into(),
        sha256: "a".repeat(64),
        byte_length: 1024,
        location: None,
    });
}

fn envelope(prefix: &str, values: &[(f64, f64)]) -> Authored {
    Authored::Envelope {
        interpolation: Interpolation::Septic,
        fallback: None,
        keys: values
            .iter()
            .enumerate()
            .map(|(index, &(time, value))| Key {
                id: format!("{prefix}.{index}"),
                time,
                value,
            })
            .collect(),
    }
}

#[test]
fn legacy_map_document_owns_one_complex_path_and_signal_ports_have_no_authored_lanes() {
    let project = legacy_map_project("surface", "Map Surface authoring", 8.0).unwrap();
    assert_eq!(VERSION, 5);
    assert_eq!(project.version, VERSION);
    assert_eq!(project.engine_version, ENGINE_VERSION);
    assert_eq!(project.routing.parameters.len(), 7);
    assert_eq!(project.instrument.c_path.as_ref().unwrap().nodes.len(), 1);
    for id in [
        "julia.seed_real",
        "julia.seed_imag",
        "julia.scale",
        "julia.turn",
    ] {
        assert!(!project.routing.parameters.iter().any(|p| p.id == id));
        assert!(project.authored_control(id).is_err());
    }
    let registry = project.registry();
    assert_eq!(registry.len(), 11);
    for (id, axis) in [
        ("julia.scale", DriveAxis::Scale),
        ("julia.turn", DriveAxis::Turn),
    ] {
        let descriptor = registry.iter().find(|d| d.id == id).unwrap();
        assert!(!descriptor.automation_eligible);
        assert!(descriptor.modulation_eligible);
        assert_eq!(descriptor.target, ParameterTarget::MapDrive { axis });
        assert_eq!(descriptor.route_depth_unit, Some(Unit::ComplexCoordinate));
        assert!(descriptor.authoring_forms.is_empty());
    }
    for id in ["julia.seed_real", "julia.seed_imag"] {
        let descriptor = registry.iter().find(|d| d.id == id).unwrap();
        assert!(descriptor.automation_eligible);
        assert!(!descriptor.modulation_eligible);
        assert_eq!(descriptor.route_depth_unit, None);
    }
    let compiled = CompiledProject::compile(project).unwrap();
    let frame = compiled.evaluate(4.0, &BTreeMap::new()).unwrap();
    let projection = frame.c_projection.unwrap();
    assert_eq!(projection.authored, [-0.745, 0.186]);
    assert_eq!(projection.resolved, projection.authored);
    assert_eq!(frame.parameters["julia.seed_real"], projection.resolved[0]);
    assert_eq!(frame.parameters["julia.seed_imag"], projection.resolved[1]);
    assert!(!frame.authored.contains_key("julia.scale"));
    assert!(!frame.parameters.contains_key("julia.scale"));
}

#[test]
fn scalar_seed_routes_or_authored_signal_ports_cannot_bypass_surface_ownership() {
    let mut project = legacy_map_project("surface", "Ownership", 8.0).unwrap();
    authored_source(&mut project, "gesture", 0.5);
    project
        .routing
        .routes
        .push(route("old-cartesian", "gesture", "julia.seed_real", 0.01));
    assert!(project.validate().is_err());
    project.routing.routes.clear();
    project.routing.parameters.push(
        instrument_parameters([-0.745, 0.186])
            .into_iter()
            .find(|p| p.id == "julia.seed_real")
            .unwrap(),
    );
    assert!(project.validate().is_err());
    project.routing.parameters.pop();
    project
        .routing
        .parameters
        .push(runtime_core::project_registry::map_drive_descriptors()[0].parameter());
    assert!(project.validate().is_err());
}

#[test]
fn native_frames_reproject_signed_drives_when_authored_c_moves() {
    let mut project = legacy_map_project("driven", "Driven c", 8.0).unwrap();
    authored_source(&mut project, "gesture", 0.5);
    project.routing.routes.extend([
        route("z.scale", "gesture", "julia.scale", 0.04),
        route("a.turn", "gesture", "julia.turn", -0.02),
    ]);
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let frame = compiled.evaluate(3.0, &BTreeMap::new()).unwrap();
    let expected = resolve(
        [-0.745, 0.186],
        &[
            DriveSample {
                route_id: "z.scale".into(),
                source_id: "gesture".into(),
                axis: DriveAxis::Scale,
                amount: 0.02,
            },
            DriveSample {
                route_id: "a.turn".into(),
                source_id: "gesture".into(),
                axis: DriveAxis::Turn,
                amount: -0.01,
            },
        ],
    )
    .unwrap();
    assert_eq!(frame.c_projection.as_ref().unwrap(), &expected);
    assert_eq!(frame.parameters["julia.seed_real"], expected.resolved[0]);
    assert_eq!(frame.parameters["julia.seed_imag"], expected.resolved[1]);
    project.instrument.c_path.as_mut().unwrap().nodes[0].c = [-0.78, 0.22];
    project.routing.routes.reverse();
    let moved = CompiledProject::compile(project)
        .unwrap()
        .evaluate(3.0, &BTreeMap::new())
        .unwrap();
    let moved_projection = moved.c_projection.unwrap();
    assert_ne!(moved_projection.scale_direction, expected.scale_direction);
    assert_ne!(
        moved_projection.contributions[0].delta,
        expected.contributions[0].delta
    );
    assert_eq!(moved_projection.contributions[0].route_id, "a.turn");
    assert_eq!(moved_projection.contributions[0].lower, [-0.78, 0.22]);
    assert_eq!(
        moved_projection.contributions.last().unwrap().upper,
        moved_projection.resolved
    );
}

#[test]
fn moving_map_span_certifies_drives_and_retimed_cache_matches_fresh_execution() {
    let mut project = legacy_map_project("moving-drive", "Moving Scale/Turn frame", 8.0).unwrap();
    // This regression retains the original v1 spatial-cache contract. Free
    // endpoint jets use a duration-aware cache, covered by the v4 tests.
    project.instrument.c_path = Some(runtime_core::project_map_path::MapPath::constant([
        -0.745, 0.186,
    ]));
    project
        .instrument
        .c_path
        .as_mut()
        .unwrap()
        .nodes
        .push(MapNode {
            id: "moving-drive.end".into(),
            time: 4.0,
            c: [-0.746, 0.187],
            jets: None,
            incoming: None,
            outgoing: None,
        });
    authored_source(&mut project, "gesture", 0.5);
    project.routing.routes.extend([
        route("scale", "gesture", "julia.scale", 0.02),
        route("turn", "gesture", "julia.turn", -0.01),
    ]);
    // This must certify every Bernstein hull of the solved curve, rather than
    // checking just its authored endpoints or a sampled preview.
    let original = CompiledProject::compile(project.clone()).unwrap();
    project.instrument.c_path.as_mut().unwrap().nodes[1].time = 6.0;
    let reused = CompiledProject::compile_reusing(project.clone(), Some(&original)).unwrap();
    assert!(reused.map_path().unwrap().diagnostics()[0].reused);
    let fresh = CompiledProject::compile(project).unwrap();
    let hulls = reused.map_path().unwrap().coordinate_hulls();
    let samples = [
        DriveSample {
            route_id: "scale".into(),
            source_id: "gesture".into(),
            axis: DriveAxis::Scale,
            amount: 0.01,
        },
        DriveSample {
            route_id: "turn".into(),
            source_id: "gesture".into(),
            axis: DriveAxis::Turn,
            amount: -0.005,
        },
    ];
    for time in [0.0, 0.5, 1.3, 3.0, 5.0, 6.0, 7.8, 8.0] {
        let frame = reused.evaluate(time, &BTreeMap::new()).unwrap();
        assert_eq!(frame, fresh.evaluate(time, &BTreeMap::new()).unwrap());
        let c = reused.authored_c(time).unwrap();
        assert!(hulls.iter().any(
            |hull| (0..2).all(|axis| { hull[axis][0] <= c[axis] && c[axis] <= hull[axis][1] })
        ));
        assert_eq!(frame.c_projection.unwrap(), resolve(c, &samples).unwrap());
    }
    let before = original
        .evaluate(1.0, &BTreeMap::new())
        .unwrap()
        .c_projection
        .unwrap();
    let after = original
        .evaluate(3.0, &BTreeMap::new())
        .unwrap()
        .c_projection
        .unwrap();
    assert_ne!(before.authored, after.authored);
    assert_ne!(before.scale_direction, after.scale_direction);
    assert_ne!(before.contributions[0].delta, after.contributions[0].delta);
}

#[test]
fn crossover_rms_can_drive_scale_and_turn_with_automated_signed_depth() {
    let mut project = legacy_map_project("rms-map", "RMS map drive", 8.0).unwrap();
    add_asset(&mut project);
    audio_source(&mut project, "low-rms", Band::Low);
    audio_source(&mut project, "high-rms", Band::High);
    project.routing.routes.extend([
        route("low.scale", "low-rms", "julia.scale", 0.02),
        route("high.turn", "high-rms", "julia.turn", -0.03),
    ]);
    project.routing.routes[0].depth.authored = envelope("scale-depth", &[(0.0, 0.0), (8.0, 0.04)]);
    let project = parse_json(&project.to_json().unwrap()).unwrap();
    let compiled = CompiledProject::compile(project).unwrap();
    let samples = BTreeMap::from([
        ("low-rms".into(), SignalSample::Valid { value: 0.5 }),
        ("high-rms".into(), SignalSample::Valid { value: 0.25 }),
    ]);
    let frame = compiled.evaluate(4.0, &samples).unwrap();
    let projection = frame.c_projection.unwrap();
    assert_eq!(projection.contributions[0].source_id, "high-rms");
    assert_eq!(projection.contributions[0].amount, -0.0075);
    assert_eq!(projection.contributions[1].source_id, "low-rms");
    assert_eq!(projection.contributions[1].amount, 0.01);
    assert_eq!(frame.authored["low.scale.depth"], 0.02);
    assert!(compiled.evaluate(4.0, &BTreeMap::new()).is_err());
}

#[test]
fn zero_and_bypassed_missing_audio_routes_stay_neutral_even_with_no_scale_turn_chart() {
    let mut project = legacy_map_project("neutral-map", "Neutral map drive", 8.0).unwrap();
    project.instrument.c_path.as_mut().unwrap().nodes[0].c = [-0.12, 0.12];
    add_asset(&mut project);
    audio_source(&mut project, "low-rms", Band::Low);
    project
        .routing
        .routes
        .push(route("low.scale", "low-rms", "julia.scale", 0.0));
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let frame = compiled.evaluate(1.0, &BTreeMap::new()).unwrap();
    assert_eq!(frame.c_projection.unwrap().resolved, [-0.12, 0.12]);
    project.routing.routes[0].depth.authored = envelope("neutral-depth", &[(0.0, 0.0), (8.0, 0.0)]);
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    assert_eq!(
        compiled
            .evaluate(4.0, &BTreeMap::new())
            .unwrap()
            .c_projection
            .unwrap()
            .resolved,
        [-0.12, 0.12]
    );
    project.routing.routes[0].depth.authored = Authored::Spline {
        spline: Spline {
            time_coordinate: AutomationClock::SongSeconds,
            coordinate: SplineCoordinate::Linear,
            continuation: EndpointContinuation::Hold,
            nodes: [0.0, 8.0]
                .into_iter()
                .enumerate()
                .map(|(index, time)| JetNode {
                    id: format!("neutral-jet.{index}"),
                    time,
                    value: 0.0,
                    velocity: 0.0,
                    acceleration: 0.0,
                    jerk: 0.0,
                })
                .collect(),
        },
    };
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    assert_eq!(
        compiled
            .evaluate(4.0, &BTreeMap::new())
            .unwrap()
            .c_projection
            .unwrap()
            .resolved,
        [-0.12, 0.12]
    );
    let mut log_depth = project.clone();
    log_depth.routing.routes[0].depth.bounds = Bounds { min: 0.5, max: 2.0 };
    if let Authored::Spline { spline } = &mut log_depth.routing.routes[0].depth.authored {
        // Zero logarithmic ordinates are a physical depth of one, never zero.
        spline.coordinate = SplineCoordinate::NaturalLog;
    }
    assert!(CompiledProject::compile(log_depth)
        .unwrap_err()
        .contains("marked multiplier chart cannot be certified"));
    project.routing.routes[0].depth.authored = Authored::Constant { value: 0.01 };
    assert!(CompiledProject::compile(project.clone())
        .unwrap_err()
        .contains("marked multiplier chart cannot be certified"));
    project.routing.routes[0].bypassed = true;
    let compiled = CompiledProject::compile(project).unwrap();
    assert_eq!(
        compiled
            .evaluate(1.0, &BTreeMap::new())
            .unwrap()
            .c_projection
            .unwrap()
            .resolved,
        [-0.12, 0.12]
    );
}

#[test]
fn real_and_imaginary_edits_share_nodes_and_roundtrip_without_projected_authorities() {
    let project = legacy_map_project("shared-nodes", "Shared c nodes", 8.0).unwrap();
    let compiled = CompiledProject::compile(project).unwrap();
    let id = compiled.project().instrument.c_path.as_ref().unwrap().nodes[0]
        .id
        .clone();
    let real = edit(
        &compiled,
        &MapEdit::Move {
            axis: MapComponent::Real,
            nodes: vec![ProjectedEdit {
                id: id.clone(),
                time_seconds: 0.0,
                physical_value: -0.78,
            }],
        },
    )
    .unwrap();
    let imag = edit(
        &real,
        &MapEdit::Move {
            axis: MapComponent::Imag,
            nodes: vec![ProjectedEdit {
                id: id.clone(),
                time_seconds: 0.0,
                physical_value: 0.22,
            }],
        },
    )
    .unwrap();
    assert_eq!(compiled.authored_c(3.0).unwrap(), [-0.745, 0.186]); // no installed mutation
    assert_eq!(real.authored_c(3.0).unwrap(), [-0.78, 0.186]);
    assert_eq!(imag.authored_c(3.0).unwrap(), [-0.78, 0.22]);
    let re = project_nodes(imag.project(), imag.transport(), MapComponent::Real).unwrap();
    let im = project_nodes(imag.project(), imag.transport(), MapComponent::Imag).unwrap();
    assert_eq!(re[0].id, im[0].id);
    assert_eq!(re[0].c, im[0].c);
    assert_eq!(re[0].physical_value, -0.78);
    assert_eq!(im[0].physical_value, 0.22);
    let saved = imag.project().to_json().unwrap();
    let restored = parse_json(&saved).unwrap();
    assert_eq!(restored.instrument.c_path, imag.project().instrument.c_path);
    assert_eq!(restored.routing.parameters.len(), 7);
    assert!(!saved.contains("c_projection"));
    assert!(!saved.contains("scale_direction"));
    assert_eq!(
        CompiledProject::compile(restored)
            .unwrap()
            .authored_c(3.0)
            .unwrap(),
        [-0.78, 0.22]
    );
}

#[test]
fn surface_node_ids_share_global_identity_and_failed_edits_leave_original_untouched() {
    let project = legacy_map_project("ids", "Node identities", 8.0).unwrap();
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let id = project.instrument.c_path.as_ref().unwrap().nodes[0]
        .id
        .clone();
    assert!(edit(
        &compiled,
        &MapEdit::Move {
            axis: MapComponent::Real,
            nodes: vec![ProjectedEdit {
                id: id.clone(),
                time_seconds: 0.0,
                physical_value: 10.0
            }]
        }
    )
    .is_err());
    assert_eq!(compiled.project(), &project);
    let mut collision = project.clone();
    collision.instrument.c_path.as_mut().unwrap().nodes[0].id = "camera.zoom".into();
    assert!(collision
        .validate()
        .unwrap_err()
        .contains("duplicate persistent ID"));
    let mut duplicate_time = project;
    duplicate_time
        .instrument
        .c_path
        .as_mut()
        .unwrap()
        .nodes
        .push(MapNode {
            id: "other.node".into(),
            time: 0.0,
            c: [-0.745, 0.186],
            jets: None,
            incoming: None,
            outgoing: None,
        });
    assert!(duplicate_time
        .validate()
        .unwrap_err()
        .contains("increase strictly"));
}

#[test]
fn v2_migration_preserves_cartesian_curves_routes_and_exact_frame_values() {
    let mut legacy = legacy_map_project("v2-project", "Preserve Cartesian history", 8.0).unwrap();
    legacy.instrument.c_path = None;
    legacy.routing.parameters = instrument_parameters([-0.745, 0.186]);
    legacy
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "julia.seed_real")
        .unwrap()
        .authored = envelope("legacy-real", &[(0.0, -0.745), (3.0, -0.72), (8.0, -0.78)]);
    legacy
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "julia.seed_imag")
        .unwrap()
        .authored = envelope("legacy-imag", &[(0.0, 0.186), (5.0, 0.2), (8.0, 0.21)]);
    authored_source(&mut legacy, "gesture", 0.5);
    legacy
        .routing
        .routes
        .push(route("legacy.re", "gesture", "julia.seed_real", 0.01));
    legacy.workspace =
        json!({"selected":{"kind":"parameter","id":"julia.seed_real"},"custom":{"keep":true}});
    let old_compiled = CompiledProject::compile(legacy.clone()).unwrap();
    let mut file = serde_json::to_value(&legacy).unwrap();
    file["version"] = json!(2);
    file["engine_version"] = json!("fractalsync-project/2");
    assert!(file["instrument"].get("c_path").is_none());
    let restored = parse_value(file.clone()).unwrap();
    assert_eq!(restored.version, VERSION);
    assert_eq!(restored.instrument.c_path, None);
    assert_eq!(restored.routing, legacy.routing);
    assert_eq!(restored.source_bindings, legacy.source_bindings);
    assert_eq!(restored.workspace, legacy.workspace);
    let migrated = CompiledProject::compile(restored.clone()).unwrap();
    for time in [0.0, 0.7, 2.2, 3.0, 4.0, 5.5, 7.5, 8.0] {
        assert_eq!(
            old_compiled.evaluate(time, &BTreeMap::new()).unwrap(),
            migrated.evaluate(time, &BTreeMap::new()).unwrap()
        );
    }
    assert_eq!(parse_json(&restored.to_json().unwrap()).unwrap(), restored);
    assert!(edit(
        &migrated,
        &MapEdit::Convert {
            axis: MapComponent::Real,
            id_prefix: "converted".into(),
            clock: None
        }
    )
    .unwrap_err()
    .contains("Cartesian routes"));
    file["instrument"]["c_path"] = json!(null);
    assert!(parse_value(file).is_err());
}

#[test]
fn legacy_curve_conversion_refuses_to_reinterpret_a_cartesian_trajectory() {
    let mut legacy = legacy_map_project("legacy-curve", "Keep trajectory", 8.0).unwrap();
    legacy.instrument.c_path = None;
    legacy.routing.parameters = instrument_parameters([-0.745, 0.186]);
    legacy
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "julia.seed_real")
        .unwrap()
        .authored = envelope("old-real", &[(0.0, -0.745), (8.0, -0.74)]);
    let compiled = CompiledProject::compile(legacy).unwrap();
    assert!(edit(
        &compiled,
        &MapEdit::Convert {
            axis: MapComponent::Real,
            id_prefix: "new".into(),
            clock: None
        }
    )
    .unwrap_err()
    .contains("Cartesian curve"));
}
