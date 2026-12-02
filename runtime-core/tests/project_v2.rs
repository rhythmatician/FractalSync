use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use runtime_core::choreography_additive_routing;
use runtime_core::choreography_routing::{
    Authored, Bounds, Clock, Depth, Document, Port, Provenance, Route, Semantic, SignalSample,
    Source, Unit,
};
use runtime_core::project::{
    parse_value, Asset, Band, CompiledAuthored, CompiledProject, DspAutomation, Marker, Project,
    SourceBinding, SourceProvider, ENGINE_VERSION, VERSION,
};
use runtime_core::project_registry::{dsp_parameter_id, AudioRmsSetting};
use runtime_core::project_spline::{EndpointContinuation, JetNode, Spline, SplineCoordinate};
use runtime_core::project_transport::{
    AutomationClock, CompiledTransport, ProjectTransport, TempoChange,
};
use serde_json::{json, Value};

/// An actual v1-shaped fixture, independent of the current constructor. The
/// zoom coordinate was editor metadata: its septic values remained physical.
fn legacy_v1() -> Value {
    json!({
        "format":"fractalsync", "version":1, "engine_version":"fractalsync-project/1",
        "id":"old-project", "title":"Preserved choreography", "duration_seconds":8.0,
        "routing": {
            "version":1,
            "parameters":[
                {
                    "id":"camera.zoom", "owner":"camera", "label":"Old zoom label",
                    "timeline_parameter":"zoom", "unit":"zoom_factor", "composition":"multiply_one_plus",
                    "edit_coordinate":"natural_log", "bounds":{"min":0.05,"max":64.0},
                    "automation_eligible":true, "modulation_eligible":true,
                    "authored":{"kind":"envelope","interpolation":"septic","keys":[
                        {"id":"zoom.start","time":0.0,"value":1.0},
                        {"id":"zoom.end","time":8.0,"value":4.0}
                    ]}
                },
                {
                    "id":"color.brightness", "owner":"color", "label":"Brightness",
                    "timeline_parameter":"brightness", "unit":"brightness", "composition":"add",
                    "edit_coordinate":"linear", "bounds":{"min":0.0,"max":1.0},
                    "automation_eligible":true, "modulation_eligible":true,
                    "authored":{"kind":"envelope","interpolation":"septic","keys":[
                        {"id":"light.start","time":0.0,"value":0.2},
                        {"id":"light.end","time":8.0,"value":0.6}
                    ]}
                }
            ],
            "sources":[{
                "id":"gesture", "label":"Gesture", "port":{"kind":"control","semantic":"normalized_level",
                "unit":"normalized_amplitude","bounds":{"min":0.0,"max":1.0}},
                "clock":{"kind":"song_seconds"},"provenance":{"kind":"unknown"}
            }],
            "routes":[
                {"id":"gesture.zoom","label":"Gesture to zoom","source_id":"gesture","parameter_id":"camera.zoom",
                 "depth":{"parameter_id":"gesture.zoom.depth","label":"Depth","unit":"unitless","bounds":{"min":0.0,"max":1.0},
                          "authored":{"kind":"constant","value":0.4}},"bypassed":false},
                {"id":"gesture.light","label":"Gesture to light","source_id":"gesture","parameter_id":"color.brightness",
                 "depth":{"parameter_id":"gesture.light.depth","label":"Depth","unit":"unitless","bounds":{"min":0.0,"max":1.0},
                          "authored":{"kind":"constant","value":0.2}},"bypassed":false}
            ]
        },
        "source_bindings":[{"source_id":"gesture","provider":{"kind":"authored","value":{"kind":"constant","value":0.25}}}],
        "assets":[], "markers":[{"id":"old-marker","label":"Return","time_seconds":4.0}],
        "workspace":{"pinned":["gesture.zoom.depth"],"external_preference":{"visible":false}},
        "instrument":{"julia_seed":[-0.733,0.211]}
    })
}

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

fn route(id: &str, source_id: &str, destination: &str, unit: Unit, depth: f64) -> Route {
    Route {
        id: id.into(),
        label: id.into(),
        source_id: source_id.into(),
        parameter_id: destination.into(),
        weight_source_id: None,
        depth: Depth {
            parameter_id: format!("{id}.depth"),
            label: "Depth".into(),
            unit,
            bounds: Bounds {
                min: -20.0,
                max: 20.0,
            },
            authored: Authored::Constant { value: depth },
        },
        bypassed: false,
        active_intervals: None,
        edit_policy: None,
    }
}

fn audio_project() -> Project {
    let mut project = Project::new("audio-project-v2", "Audio recipe", 2.0).unwrap();
    project.assets.push(Asset {
        id: "song".into(),
        name: "song.wav".into(),
        media_type: "audio/wav".into(),
        sha256: "a".repeat(64),
        byte_length: 4096,
        location: None,
    });
    project.routing.sources.push(source("rms"));
    project.source_bindings.push(SourceBinding {
        source_id: "rms".into(),
        provider: SourceProvider::AudioRms {
            asset_id: "song".into(),
            band: Band::Low,
            low_hz: 180.0,
            high_hz: 1600.0,
            rms_window_seconds: 0.045,
            normalization_gain: 2.0,
            automation: BTreeMap::new(),
        },
    });
    project.routing.routes.push(route(
        "rms.brightness",
        "rms",
        "color.brightness",
        Unit::Unitless,
        0.1,
    ));
    project
}

fn spline(clock: AutomationClock, points: &[(f64, f64)]) -> Authored {
    Authored::Spline {
        spline: Spline {
            time_coordinate: clock,
            coordinate: SplineCoordinate::Linear,
            continuation: EndpointContinuation::Hold,
            nodes: points
                .iter()
                .enumerate()
                .map(|(i, &(time, value))| JetNode {
                    id: format!("spline-node-{i}"),
                    time,
                    value,
                    velocity: 0.0,
                    acceleration: 0.0,
                    jerk: 0.0,
                })
                .collect(),
        },
    }
}

#[test]
fn angular_interpolation_requires_an_angular_control() {
    let mut project = Project::new("typed-coordinate", "Typed coordinate", 8.0).unwrap();
    let mut angular = spline(AutomationClock::SongSeconds, &[(0.0, 0.2), (8.0, 0.6)]);
    if let Authored::Spline { spline } = &mut angular {
        spline.coordinate = SplineCoordinate::UnwrappedRadians;
    }
    project.routing.parameters[1].authored = angular.clone();
    assert!(project.validate().unwrap_err().contains("radians-valued"));
    project.routing.parameters[1].authored = Authored::Constant { value: 0.4 };
    project
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "camera.rotation")
        .unwrap()
        .authored = angular;
    project.validate().unwrap();
}

#[test]
fn v1_migration_preserves_routing_values_bits_ids_and_physical_septic_semantics() {
    let value = legacy_v1();
    let original: Document = serde_json::from_value(value["routing"].clone()).unwrap();
    original.validate().unwrap();
    let project = parse_value(value.clone()).unwrap();
    assert_eq!(project.version, VERSION);
    assert_eq!(project.engine_version, ENGINE_VERSION);
    assert_eq!(project.routing.version, 2);
    assert_eq!(project.routing.parameters[..2], original.parameters);
    assert_eq!(project.routing.sources, original.sources);
    assert_eq!(project.routing.routes, original.routes);
    assert_eq!(
        serde_json::to_value(&project.source_bindings).unwrap(),
        value["source_bindings"]
    );
    assert_eq!(project.workspace, value["workspace"]);
    assert_eq!(
        serde_json::to_value(&project.markers).unwrap(),
        value["markers"]
    );
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let signals = BTreeMap::from([("gesture".into(), SignalSample::Valid { value: 0.25 })]);
    for time in [0.0, 0.25, 1.0, 2.7, 4.0, 6.3, 7.5, 8.0] {
        let expected_zoom = original
            .evaluate("camera.zoom", time, &signals)
            .unwrap()
            .resolved_physical
            .unwrap();
        let expected_light =
            choreography_additive_routing::evaluate(&original, "color.brightness", time, &signals)
                .unwrap()
                .resolved_physical
                .unwrap();
        let frame = compiled.evaluate(time, &BTreeMap::new()).unwrap();
        assert_eq!(
            frame.parameters["camera.zoom"].to_bits(),
            expected_zoom.to_bits(),
            "zoom at {time}"
        );
        assert_eq!(
            frame.parameters["color.brightness"].to_bits(),
            expected_light.to_bits(),
            "light at {time}"
        );
        assert_eq!(frame.parameters["julia.seed_real"], -0.733);
        assert_eq!(frame.parameters["julia.seed_imag"], 0.211);
    }
    // ln(1) and ln(4) would instead give 2 at the midpoint. V1 stays physical.
    assert_eq!(compiled.authored(4.0).unwrap()["camera.zoom"], 2.5);
    let restored = parse_value(serde_json::to_value(project).unwrap()).unwrap();
    assert_eq!(compiled.project(), &restored);
}

#[test]
fn v1_migration_refuses_unknown_fields_versions_and_unrepresentable_seeds() {
    let mut invalid = legacy_v1();
    invalid["instrument"]["julia_seed"][0] = json!(1.0e8);
    assert!(parse_value(invalid)
        .unwrap_err()
        .contains("supported range"));
    let mut invalid = legacy_v1();
    invalid["engine_version"] = json!("fractalsync-project/999");
    assert!(parse_value(invalid).is_err());
    let mut invalid = legacy_v1();
    invalid["unprocessed_evidence"] = json!({"data":"retain elsewhere"});
    assert!(parse_value(invalid).unwrap_err().contains("unknown field"));
    let mut invalid = legacy_v1();
    invalid["version"] = json!(999);
    assert!(parse_value(invalid).is_err());
}

#[test]
fn legacy_cartesian_instrument_controls_keep_typed_routes_and_unwrapped_values() {
    let mut project = Project::new("all-controls", "Registered controls", 4.0).unwrap();
    // This is the preserved v2 scalar contract. New v3 projects instead own one
    // Map path and expose signal-only Scale/Turn ports; migration must retain
    // these independently authored Cartesian lanes and routes without changes.
    project.instrument.c_path = None;
    project.instrument.scale_twist_path = None;
    project.routing.parameters =
        runtime_core::project_registry::instrument_parameters([-0.745, 0.186]);
    project.routing.sources.push(source("gesture"));
    project.source_bindings.push(SourceBinding {
        source_id: "gesture".into(),
        provider: SourceProvider::Authored {
            value: Authored::Constant { value: 0.25 },
        },
    });
    let cases = [
        ("camera.center_real", Unit::ComplexCoordinate, 0.4, 0.8),
        ("camera.center_imag", Unit::ComplexCoordinate, -0.2, -0.6),
        (
            "camera.rotation",
            Unit::Radians,
            10.0 * std::f64::consts::TAU,
            3.0,
        ),
        ("julia.seed_real", Unit::ComplexCoordinate, -0.733, 0.1),
        ("julia.seed_imag", Unit::ComplexCoordinate, 0.211, -0.1),
        ("color.palette_phase", Unit::Turns, 7.25, 0.4),
        ("color.saturation", Unit::NormalizedScalar, 0.5, 0.2),
    ];
    for (id, unit, baseline, depth) in cases {
        project
            .routing
            .parameters
            .iter_mut()
            .find(|p| p.id == id)
            .unwrap()
            .authored = Authored::Constant { value: baseline };
        project
            .routing
            .routes
            .push(route(&format!("gesture.{id}"), "gesture", id, unit, depth));
    }
    let restored = parse_value(serde_json::to_value(&project).unwrap()).unwrap();
    let compiled = CompiledProject::compile(restored).unwrap();
    let frame = compiled.evaluate(1.0, &BTreeMap::new()).unwrap();
    for (id, _, baseline, depth) in cases {
        assert_eq!(frame.parameters[id], baseline + depth * 0.25, "{id}");
    }
    assert!(frame.parameters["camera.rotation"] > 10.0 * std::f64::consts::TAU);
    assert!(frame.parameters["color.palette_phase"] > 7.0);
    let rotation = project
        .routing
        .routes
        .iter_mut()
        .find(|r| r.parameter_id == "camera.rotation")
        .unwrap();
    rotation.depth.unit = Unit::Turns;
    assert!(project.validate().unwrap_err().contains("depth unit"));
    let rotation = project
        .routing
        .routes
        .iter_mut()
        .find(|r| r.parameter_id == "camera.rotation")
        .unwrap();
    rotation.depth.unit = Unit::Radians;
    project.routing.sources[0].port = Port::Control {
        semantic: Semantic::NormalizedLevel,
        unit: Unit::Hertz,
        bounds: Bounds { min: 0.0, max: 1.0 },
    };
    assert!(project.validate().is_err());
}

#[test]
fn score_splines_require_a_zero_jet_at_each_hard_tempo_change() {
    let mut project = Project::new("score-curves", "Tempo-aware authoring", 6.0).unwrap();
    project.transport.tempo_changes.push(TempoChange {
        quarter_notes: 4.0,
        quarter_notes_per_minute: 60.0,
    });
    let center = project
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "camera.center_real")
        .unwrap();
    center.authored = spline(
        AutomationClock::ScoreQuarterNotes,
        &[(0.0, 0.0), (8.0, 1.0)],
    );
    assert!(project.validate().unwrap_err().contains("tempo change 4"));
    let center = project
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "camera.center_real")
        .unwrap();
    center.authored = spline(
        AutomationClock::ScoreQuarterNotes,
        &[(0.0, 0.0), (4.0, 0.4), (8.0, 1.0)],
    );
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    assert_eq!(
        compiled.evaluate(2.0, &BTreeMap::new()).unwrap().parameters["camera.center_real"],
        0.4
    );
    assert_eq!(
        compiled
            .evaluate(4.0, &BTreeMap::new())
            .unwrap()
            .musical_position
            .quarter_notes,
        6.0
    );
    let center = project
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "camera.center_real")
        .unwrap();
    let Authored::Spline { spline } = &mut center.authored else {
        panic!("expected spline")
    };
    spline.nodes[1].velocity = 0.01;
    assert!(project.validate().unwrap_err().contains("tempo change 4"));
    // An independent seconds trajectory does not inherit tempo discontinuities.
    let center = project
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "camera.center_real")
        .unwrap();
    let Authored::Spline { spline } = &mut center.authored else {
        panic!("expected spline")
    };
    spline.time_coordinate = AutomationClock::SongSeconds;
    spline.nodes[2].time = 6.0;
    project.validate().unwrap();
}

#[test]
fn compiled_curve_owns_its_certified_transport_after_authoring_changes() {
    let mut map = ProjectTransport::default();
    let transport = CompiledTransport::compile(&map).unwrap();
    let authored = spline(
        AutomationClock::ScoreQuarterNotes,
        &[(0.0, 0.2), (4.0, 0.8)],
    );
    let bounds = Bounds { min: 0.0, max: 1.0 };
    let original = CompiledAuthored::compile(&authored, &bounds, 4.0, &transport).unwrap();
    let before: Vec<_> = [0.0, 0.5, 1.0, 2.0, 3.0]
        .into_iter()
        .map(|time| original.evaluate(time).unwrap())
        .collect();

    // Editing or dropping the author's map cannot replace the indices retained
    // by a curve. A new compiled curve must explicitly accept the new clock.
    map.tempo_changes[0].quarter_notes_per_minute = 60.0;
    let slower = CompiledTransport::compile(&map).unwrap();
    let edited = CompiledAuthored::compile(&authored, &bounds, 4.0, &slower).unwrap();
    assert!(original.evaluate(1.0).unwrap() > edited.evaluate(1.0).unwrap());
    map.tempo_changes.push(TempoChange {
        quarter_notes: 2.0,
        quarter_notes_per_minute: 90.0,
    });
    let discontinuous = CompiledTransport::compile(&map).unwrap();
    assert!(CompiledAuthored::compile(&authored, &bounds, 4.0, &discontinuous).is_err());
    drop(map);
    drop(transport);
    drop(slower);
    drop(discontinuous);

    // The API exposes only time at evaluation, so no caller can supply a
    // different transport after the C³ checks have already succeeded.
    let evaluate: fn(&CompiledAuthored, f64) -> Result<f64, String> = CompiledAuthored::evaluate;
    let cloned = original.clone();
    for (time, expected) in [0.0, 0.5, 1.0, 2.0, 3.0].into_iter().zip(before) {
        assert_eq!(
            evaluate(&original, time).unwrap().to_bits(),
            expected.to_bits()
        );
        assert_eq!(
            evaluate(&cloned, time).unwrap().to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn dsp_controls_override_numeric_defaults_and_have_global_persistent_ids() {
    let mut project = audio_project();
    let SourceProvider::AudioRms { automation, .. } = &mut project.source_bindings[0].provider
    else {
        panic!("expected RMS")
    };
    automation.insert(
        "normalization_gain".into(),
        DspAutomation {
            bounds: Bounds {
                min: 0.0,
                max: 10.0,
            },
            authored: Authored::Constant { value: 3.0 },
        },
    );
    let gain_id = dsp_parameter_id("rms", AudioRmsSetting::NormalizationGain);
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    assert_eq!(compiled.authored(0.5).unwrap()[&gain_id], 3.0);
    let window_id = dsp_parameter_id("rms", AudioRmsSetting::RmsWindowSeconds);
    assert_eq!(compiled.authored(0.5).unwrap()[&window_id], 0.045);
    let SourceProvider::AudioRms { automation, .. } = &mut project.source_bindings[0].provider
    else {
        panic!("expected RMS")
    };
    automation.clear();
    assert_eq!(
        CompiledProject::compile(project.clone())
            .unwrap()
            .authored(0.5)
            .unwrap()[&gain_id],
        2.0
    );
    project.markers.push(Marker {
        id: window_id.clone(),
        label: "Collision".into(),
        time_seconds: 0.0,
    });
    assert!(project.validate().unwrap_err().contains(&window_id));
    project.markers.clear();
    let SourceProvider::AudioRms { automation, .. } = &mut project.source_bindings[0].provider
    else {
        panic!("expected RMS")
    };
    let mut authored = spline(AutomationClock::SongSeconds, &[(0.0, 1.0), (2.0, 2.0)]);
    let Authored::Spline { spline } = &mut authored else {
        panic!("expected spline")
    };
    spline.nodes[0].id = "camera.zoom".into();
    automation.insert(
        "normalization_gain".into(),
        DspAutomation {
            bounds: Bounds { min: 0.0, max: 4.0 },
            authored,
        },
    );
    assert!(project
        .validate()
        .unwrap_err()
        .contains("duplicate persistent ID"));
}

/// Exercise the actual long-lived native host without media-decoder or browser
/// dependencies. Each response is drained before writing the next request.
fn protocol(requests: &[Value]) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_fractalsync_project"))
        .arg("serve")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let mut replies = Vec::new();
    for request in requests {
        serde_json::to_writer(&mut input, request).unwrap();
        input.write_all(b"\n").unwrap();
        input.flush().unwrap();
        let mut line = String::new();
        assert!(output.read_line(&mut line).unwrap() > 0);
        replies.push(serde_json::from_str(&line).unwrap());
    }
    drop(input);
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    replies
}

#[test]
fn native_host_cache_identity_changes_for_recipe_tempo_and_duration_only() {
    let original = audio_project();
    let mut presentation = original.clone();
    presentation.title = "Only presentation changed".into();
    presentation.workspace = json!({"pinned":["camera.zoom"]});
    presentation.routing.parameters[0].authored = Authored::Constant { value: 2.0 };
    let mut tempo = original.clone();
    tempo.transport.tempo_changes[0].quarter_notes_per_minute = 90.0;
    let mut duration = original.clone();
    duration.duration_seconds = 3.0;
    let mut recipe = original.clone();
    let SourceProvider::AudioRms { automation, .. } = &mut recipe.source_bindings[0].provider
    else {
        panic!("expected RMS")
    };
    automation.insert(
        "normalization_gain".into(),
        DspAutomation {
            bounds: Bounds {
                min: 0.0,
                max: 10.0,
            },
            authored: Authored::Constant { value: 3.0 },
        },
    );
    let mut asset = original.clone();
    asset.assets[0].sha256 = "b".repeat(64);
    let mut requests = Vec::new();
    for project in [original, presentation, tempo, duration, recipe, asset] {
        requests.push(json!({"op":"load","project":project}));
        requests.push(json!({"op":"audio_key","source_id":"rms"}));
    }
    let results = protocol(&requests);
    assert!(
        results.iter().all(|r| r.get("error").is_none()),
        "{results:?}"
    );
    let keys: Vec<_> = results
        .chunks_exact(2)
        .map(|pair| pair[1]["result"]["key"].as_str().unwrap())
        .collect();
    assert_eq!(keys[0], keys[1]);
    for key in &keys[2..] {
        assert_ne!(keys[0], *key);
    }
}

#[test]
fn native_host_invalidates_prepared_audio_and_disk_cache_after_a_tempo_edit() {
    let files = tempfile::tempdir().unwrap();
    let pcm_path = files.path().join("native.f32le");
    let cache_path = files.path().join("analysis.json");
    let pcm: Vec<u8> = (0..4800)
        .flat_map(|i| {
            (0.3 * (std::f64::consts::TAU * 80.0 * i as f64 / 48000.0).sin() as f32).to_le_bytes()
        })
        .collect();
    std::fs::write(&pcm_path, pcm).unwrap();
    let original = audio_project();
    let mut renamed = original.clone();
    renamed.title = "Rename retains prepared audio".into();
    let mut tempo = original.clone();
    tempo.transport.tempo_changes[0].quarter_notes_per_minute = 90.0;
    let requests = [
        json!({"op":"load","project":original}),
        json!({"op":"audio","source_id":"rms","pcm_path":pcm_path,"cache_path":cache_path,"sample_rate":48000}),
        json!({"op":"frame","time_seconds":0.05}),
        json!({"op":"load","project":renamed}),
        json!({"op":"frame","time_seconds":0.05}),
        json!({"op":"load","project":tempo}),
        json!({"op":"frame","time_seconds":0.05}),
        json!({"op":"audio","source_id":"rms","pcm_path":"","cache_path":cache_path,"sample_rate":0}),
        json!({"op":"audio","source_id":"rms","pcm_path":pcm_path,"cache_path":cache_path,"sample_rate":48000}),
        json!({"op":"audio","source_id":"rms","pcm_path":"","cache_path":cache_path,"sample_rate":0}),
        json!({"op":"frame","time_seconds":0.05}),
    ];
    let results = protocol(&requests);
    for index in [0, 1, 2, 3, 4, 5, 8, 9, 10] {
        assert!(
            results[index].get("error").is_none(),
            "request {index}: {}",
            results[index]
        );
    }
    assert_eq!(results[1]["result"]["cache_hit"], false);
    assert!(results[6]["error"]
        .as_str()
        .unwrap()
        .contains("missing or invalid source"));
    assert!(results[7].get("error").is_some());
    assert_eq!(results[8]["result"]["cache_hit"], false);
    assert_eq!(results[9]["result"]["cache_hit"], true);
    assert_eq!(
        results[2]["result"]["parameters"],
        results[4]["result"]["parameters"]
    );
}
