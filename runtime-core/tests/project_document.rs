use std::collections::BTreeMap;

use runtime_core::choreography_additive_routing;
use runtime_core::choreography_routing::{
    Authored, Bounds, Clock, Depth, Interpolation, Key, Port, Provenance, Route, Semantic,
    SignalSample, Source, Unit,
};
use runtime_core::project::{
    parse_json, Asset, Band, CompiledProject, Marker, Project, SourceBinding, SourceProvider,
    ENGINE_VERSION,
};
use serde_json::json;

fn envelope(prefix: &str, values: &[(f64, f64)]) -> Authored {
    Authored::Envelope {
        interpolation: Interpolation::Septic,
        keys: values
            .iter()
            .enumerate()
            .map(|(index, &(time, value))| Key {
                id: format!("{prefix}.{index}"),
                time,
                value,
            })
            .collect(),
        fallback: None,
    }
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

fn route(id: &str, source_id: &str, parameter_id: &str, depth: f64) -> Route {
    Route {
        id: id.into(),
        label: id.into(),
        source_id: source_id.into(),
        parameter_id: parameter_id.into(),
        weight_source_id: None,
        depth: Depth {
            parameter_id: format!("{id}.depth"),
            label: "Depth".into(),
            unit: Unit::Unitless,
            bounds: Bounds {
                min: -0.9,
                max: 1.0,
            },
            authored: Authored::Constant { value: depth },
        },
        bypassed: false,
        active_intervals: None,
        edit_policy: None,
    }
}

fn authored_project() -> Project {
    let mut project = Project::new("project-one", "Independent choreography", 12.0).unwrap();
    project.routing.parameters[0].authored =
        envelope("zoom", &[(0.0, 1.0), (4.0, 2.0), (12.0, 1.5)]);
    project.routing.sources.push(source("pulse"));
    project.source_bindings.push(SourceBinding {
        source_id: "pulse".into(),
        provider: SourceProvider::Authored {
            value: envelope("pulse-keys", &[(0.0, 0.2), (5.0, 0.8), (12.0, 0.4)]),
        },
    });
    project
        .routing
        .routes
        .push(route("pulse-zoom", "pulse", "camera.zoom", 0.3));
    project.routing.routes[0].depth.authored =
        envelope("depth", &[(0.0, 0.0), (6.0, 0.4), (12.0, 0.0)]);
    project
        .routing
        .routes
        .push(route("pulse-brightness", "pulse", "color.brightness", 0.2));
    project.markers.push(Marker {
        id: "cue-a".into(),
        label: "A".into(),
        time_seconds: 3.5,
    });
    project
}

fn audio_project() -> Project {
    let mut project = Project::new("audio-project", "Unresolved audio", 12.0).unwrap();
    project.assets.push(Asset {
        id: "song".into(),
        name: "song.wav".into(),
        media_type: "audio/wav".into(),
        sha256: "a".repeat(64),
        byte_length: 4096,
        location: Some("media/song.wav".into()),
    });
    project.routing.sources.push(source("low-rms"));
    project.source_bindings.push(SourceBinding {
        source_id: "low-rms".into(),
        provider: SourceProvider::AudioRms {
            asset_id: "song".into(),
            band: Band::Low,
            low_hz: 180.0,
            high_hz: 1600.0,
            rms_window_seconds: 0.045,
            normalization_gain: 1.0,
            automation: BTreeMap::new(),
        },
    });
    project
        .routing
        .routes
        .push(route("low-zoom", "low-rms", "camera.zoom", 0.4));
    project
}

#[test]
fn new_project_roundtrips_without_media_or_dummy_keyframes() {
    let project = Project::new("new-project", "Untitled", 60.0).unwrap();
    assert!(project.routing.sources.is_empty());
    assert!(project.routing.routes.is_empty());
    assert!(project.assets.is_empty());
    assert!(project.routing.evidence_scope.is_none());
    assert!(project
        .routing
        .parameters
        .iter()
        .all(|p| matches!(p.authored, Authored::Constant { .. })));
    assert_eq!(project, parse_json(&project.to_json().unwrap()).unwrap());
    let compiled = CompiledProject::compile(project).unwrap();
    let first = compiled.evaluate(0.0, &BTreeMap::new()).unwrap();
    let last = compiled.evaluate(60.0, &BTreeMap::new()).unwrap();
    assert_eq!(first.parameters, last.parameters);
    assert!((first.parameters["camera.zoom"] - 1.35).abs() < 1e-15);
    assert_eq!(first.parameters["color.brightness"], 0.4);
    assert_eq!(first.authored["camera.zoom"], 1.35);
    assert!(compiled.evaluate(60.1, &BTreeMap::new()).is_err());
    assert!(compiled.authored(f64::NAN).is_err());
}

#[test]
fn native_instrument_registry_rejects_missing_renamed_and_extra_parameters() {
    for surface in [false, true] {
        let mut original = Project::new("registry", "Registry", 10.0).unwrap();
        if !surface {
            original.instrument.c_path = None;
            original.instrument.scale_twist_path = None;
            original.routing.parameters =
                runtime_core::project_registry::instrument_parameters([-0.745, 0.186]);
        }
        for removed in 0..original.routing.parameters.len() {
            // This optional v6 extension is absent from retained v5 files.
            // Removing it deliberately selects the saved fixed metric.
            if original.routing.parameters[removed].id == runtime_core::project_registry::SHORE_PERMEABILITY {
                continue;
            }
            let mut project = original.clone();
            project.routing.parameters.remove(removed);
            assert!(project
                .validate()
                .unwrap_err()
                .contains("requires parameter"));
        }
    }
    let mut renamed = Project::new("registry", "Registry", 10.0).unwrap();
    renamed.routing.parameters[0].id = "camera.unbound".into();
    assert!(renamed
        .validate()
        .unwrap_err()
        .contains("unsupported native instrument parameter"));

    let mut extra = Project::new("registry", "Registry", 10.0).unwrap();
    let mut parameter = extra.routing.parameters[0].clone();
    parameter.id = "camera.other".into();
    extra.routing.parameters.push(parameter);
    assert!(extra
        .validate()
        .unwrap_err()
        .contains("unsupported native instrument parameter"));
}

#[test]
fn native_instrument_registry_preserves_bindings_and_safe_bounds() {
    // Each swapped descriptor is valid to the generic routing contract, but it
    // cannot drive the native renderer's control registered under that ID.
    let mut swapped = Project::new("registry", "Registry", 10.0).unwrap();
    swapped.routing.parameters[0].id = "color.brightness".into();
    swapped.routing.parameters[1].id = "camera.zoom".into();
    assert!(swapped
        .validate()
        .unwrap_err()
        .contains("descriptor does not match"));

    let mut wrong_owner = Project::new("registry", "Registry", 10.0).unwrap();
    wrong_owner.routing.parameters[0].owner = "color".into();
    assert!(wrong_owner
        .validate()
        .unwrap_err()
        .contains("descriptor does not match"));

    for (index, bounds) in [
        (
            0,
            Bounds {
                min: 0.01,
                max: 64.0,
            },
        ),
        (
            0,
            Bounds {
                min: 0.05,
                max: 65.0,
            },
        ),
        (
            1,
            Bounds {
                min: -0.1,
                max: 1.0,
            },
        ),
        (1, Bounds { min: 0.0, max: 1.1 }),
    ] {
        let mut invalid = Project::new("registry", "Registry", 10.0).unwrap();
        invalid.routing.parameters[index].bounds = bounds;
        assert!(invalid.validate().unwrap_err().contains("must stay within"));
    }

    let mut editable = Project::new("registry", "Registry", 10.0).unwrap();
    editable.routing.parameters[0].bounds = Bounds { min: 1.0, max: 8.0 };
    editable.routing.parameters[0].label = "Zoom shape".into();
    editable.routing.parameters[0].authored = envelope("custom", &[(0.0, 1.0), (10.0, 8.0)]);
    editable.routing.parameters[1].bounds = Bounds { min: 0.2, max: 0.8 };
    editable.routing.parameters[1].authored_editable = Some(false);
    editable.routing.parameters[1].automation_eligible = false;
    editable.routing.parameters[1].modulation_eligible = false;
    let compiled = CompiledProject::compile(editable.clone()).unwrap();
    assert_eq!(compiled.project(), &editable);
    assert_eq!(
        compiled.evaluate(5.0, &BTreeMap::new()).unwrap().parameters["camera.zoom"],
        4.5
    );
}

#[test]
fn compact_authored_roundtrip_and_workspace_changes_preserve_evaluation() {
    let project = authored_project();
    let serialized = project.to_json().unwrap();
    assert!(serialized.len() < 10_000);
    let mut restored = parse_json(&serialized).unwrap();
    assert_eq!(restored, project);
    restored.workspace = json!({"pinned": ["pulse-zoom.depth"], "zoom": 4, "collapsed": ["color"]});
    restored.markers[0].time_seconds = 10.0;
    let before = CompiledProject::compile(project).unwrap();
    let after = CompiledProject::compile(restored).unwrap();
    for time in [0.0, 0.001, 3.5, 4.0, 4.001, 5.0, 6.0, 11.999, 12.0] {
        assert_eq!(
            before.evaluate(time, &BTreeMap::new()).unwrap(),
            after.evaluate(time, &BTreeMap::new()).unwrap()
        );
    }
}

#[test]
fn compiled_execution_matches_existing_routing_authority() {
    let mut project = authored_project();
    project
        .routing
        .routes
        .push(route("a-zoom", "pulse", "camera.zoom", -0.1));
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    for time in [0.0, 2.9, 4.0, 5.0, 6.01, 12.0] {
        let frame = compiled.evaluate(time, &BTreeMap::new()).unwrap();
        let zoom = project
            .routing
            .evaluate("camera.zoom", time, &frame.sources)
            .unwrap();
        let brightness = choreography_additive_routing::evaluate(
            &project.routing,
            "color.brightness",
            time,
            &frame.sources,
        )
        .unwrap();
        assert_eq!(
            frame.parameters["camera.zoom"].to_bits(),
            zoom.resolved_physical.unwrap().to_bits()
        );
        assert_eq!(
            frame.parameters["color.brightness"].to_bits(),
            brightness.resolved_physical.unwrap().to_bits()
        );
        assert_eq!(
            frame.authored["pulse-zoom.depth"],
            zoom.routes
                .iter()
                .find(|r| r.route_id == "pulse-zoom")
                .unwrap()
                .depth
        );
    }
    project.routing.routes.reverse();
    project.routing.parameters.reverse();
    let reordered = CompiledProject::compile(project).unwrap();
    assert_eq!(
        compiled.evaluate(5.7, &BTreeMap::new()).unwrap(),
        reordered.evaluate(5.7, &BTreeMap::new()).unwrap()
    );
}

#[test]
fn physical_interpolation_is_not_reinterpreted_as_log_interpolation() {
    let mut project = Project::new("physical", "Physical interpolation", 10.0).unwrap();
    project.routing.parameters[0].authored = envelope("zoom", &[(0.0, 1.0), (10.0, 9.0)]);
    let compiled = CompiledProject::compile(project).unwrap();
    assert_eq!(compiled.authored(5.0).unwrap()["camera.zoom"], 5.0);
}

#[test]
fn endpoint_roundoff_does_not_reject_a_bounded_native_curve() {
    let mut project = Project::new("bounded", "Bounded source", 1.0).unwrap();
    project.routing.sources.push(source("bounded-source"));
    project.source_bindings.push(SourceBinding {
        source_id: "bounded-source".into(),
        provider: SourceProvider::Authored {
            value: envelope("source-bound", &[(0.0, 0.0), (1.0, 1.0)]),
        },
    });
    project.routing.parameters[1].authored = envelope("bright-bound", &[(0.0, 0.0), (1.0, 1.0)]);
    project
        .routing
        .routes
        .push(route("bounded-route", "bounded-source", "camera.zoom", 0.2));
    let compiled = CompiledProject::compile(project).unwrap();
    for time in [0.99999, 0.99999999, 0.999999999, 1.0] {
        let frame = compiled.evaluate(time, &BTreeMap::new()).unwrap();
        assert!((0.0..=1.0).contains(&frame.parameters["color.brightness"]));
        assert!((0.0..=1.0).contains(&frame.authored["bounded-source"]));
    }
}

#[test]
fn authored_view_opens_without_reading_assets_and_missing_active_sources_fail() {
    // The relative path deliberately has no corresponding file. Compilation
    // and authored plotting operate only on document metadata.
    let project = audio_project();
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let values = compiled.authored(4.0).unwrap();
    assert_eq!(values["low-zoom.depth"], 0.4);
    assert!(!values.contains_key("low-rms"));
    assert!(compiled
        .evaluate(4.0, &BTreeMap::new())
        .unwrap_err()
        .contains("missing or invalid"));
    let valid = BTreeMap::from([("low-rms".into(), SignalSample::Valid { value: 0.5 })]);
    assert!(compiled.evaluate(4.0, &valid).unwrap().parameters["camera.zoom"] > 1.35);
    for invalid in [
        SignalSample::Invalid {
            reason: "unavailable".into(),
        },
        SignalSample::Valid { value: 1.1 },
        SignalSample::Valid { value: f64::NAN },
    ] {
        assert!(compiled
            .evaluate(4.0, &BTreeMap::from([("low-rms".into(), invalid)]))
            .is_err());
    }
    let silence = compiled
        .evaluate(
            4.0,
            &BTreeMap::from([("low-rms".into(), SignalSample::Silent)]),
        )
        .unwrap();
    assert_eq!(silence.sources["low-rms"], SignalSample::Silent);
}

#[test]
fn zero_and_bypass_survive_roundtrip_and_do_not_require_missing_audio() {
    let mut project = audio_project();
    project.routing.routes[0].depth.authored = Authored::Constant { value: 0.0 };
    let zero = CompiledProject::compile(parse_json(&project.to_json().unwrap()).unwrap()).unwrap();
    assert!(zero.evaluate(1.0, &BTreeMap::new()).is_ok());
    assert_eq!(zero.project().routing.routes[0].id, "low-zoom");
    assert!(!zero.project().routing.routes[0].bypassed);
    project.routing.routes[0].depth.authored = Authored::Constant { value: 0.8 };
    project.routing.routes[0].bypassed = true;
    let bypass =
        CompiledProject::compile(parse_json(&project.to_json().unwrap()).unwrap()).unwrap();
    assert!(bypass.evaluate(1.0, &BTreeMap::new()).is_ok());
    assert!(bypass.project().routing.routes[0].bypassed);
    assert_eq!(bypass.project().routing.routes.len(), 1);
    assert_eq!(bypass.authored(1.0).unwrap()["low-zoom.depth"], 0.8);
}

#[test]
fn external_samples_cannot_override_authored_sources() {
    let compiled = CompiledProject::compile(authored_project()).unwrap();
    let injected = BTreeMap::from([("pulse".into(), SignalSample::Valid { value: 1.0 })]);
    assert_eq!(
        compiled.evaluate(2.0, &injected).unwrap(),
        compiled.evaluate(2.0, &BTreeMap::new()).unwrap()
    );
}

#[test]
fn invalid_versions_unknown_fields_and_workspace_are_rejected() {
    let baseline = serde_json::to_value(authored_project()).unwrap();
    for (field, value) in [
        ("version", json!(999)),
        ("format", json!("other")),
        ("engine_version", json!("fractalsync-project/999")),
        ("workspace", json!([])),
        ("unexpected", json!(true)),
    ] {
        let mut bad = baseline.clone();
        bad[field] = value;
        assert!(parse_json(&bad.to_string()).is_err(), "{field}");
    }
    let mut without_workspace = baseline;
    without_workspace
        .as_object_mut()
        .unwrap()
        .remove("workspace");
    assert_eq!(
        parse_json(&without_workspace.to_string())
            .unwrap()
            .workspace,
        json!({})
    );
    assert_eq!(authored_project().engine_version, ENGINE_VERSION);
}

#[test]
fn bad_references_colliding_ids_and_unsupported_types_are_rejected() {
    let mut bad = authored_project();
    bad.source_bindings.clear();
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.source_bindings.push(bad.source_bindings[0].clone());
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.source_bindings[0].source_id = "missing".into();
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.routes[0].source_id = "missing".into();
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.markers[0].id = "camera.zoom".into();
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.routes[1].depth.parameter_id = "pulse-zoom.depth".into();
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.parameters[1].authored = envelope("zoom", &[(0.0, 0.2), (12.0, 0.3)]);
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.sources[0].port = Port::Audio { channels: 2 };
    bad.routing.sources[0].clock = Clock::AudioSamples {
        sample_rate_hz: 48000,
    };
    assert!(bad.validate().is_err());
    let mut bad = audio_project();
    bad.assets.clear();
    assert!(bad.validate().is_err());
}

#[test]
fn legacy_and_non_c3_authoring_are_rejected_without_conversion() {
    use runtime_core::choreography_routing::{ActiveInterval, EvidenceScope};
    let mut bad = authored_project();
    bad.routing.evidence_scope = Some(EvidenceScope {
        fps: 60,
        parameters: vec![],
        sources: vec![],
    });
    assert!(bad.validate().is_err());
    for interpolation in [Interpolation::Linear, Interpolation::Quintic] {
        let mut bad = authored_project();
        if let Authored::Envelope {
            interpolation: value,
            ..
        } = &mut bad.routing.parameters[0].authored
        {
            *value = interpolation;
        }
        assert!(bad.validate().is_err());
    }
    let mut bad = authored_project();
    bad.routing.sources[0].provenance = Provenance::RecordedStudio {
        score_sha256: "a".repeat(64),
        input_sha256: "b".repeat(64),
        additional_input_sha256: vec![],
    };
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.routes[0].active_intervals = Some(vec![ActiveInterval {
        start_seconds: 0.0,
        end_seconds: 4.0,
    }]);
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.routes[0].weight_source_id = Some("pulse".into());
    assert!(bad.validate().is_err());
}

#[test]
fn invalid_time_numeric_bounds_and_asset_locations_are_rejected() {
    for duration in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(Project::new("id", "Title", duration).is_err());
    }
    for location in [
        "../song.wav",
        "/song.wav",
        "C:/song.wav",
        "media/../song.wav",
        "media\\song.wav",
        "media//song.wav",
        "media/.. /song.wav",
        "media/song.wav.",
    ] {
        let mut bad = audio_project();
        bad.assets[0].location = Some(location.into());
        assert!(bad.validate().is_err(), "{location}");
    }
    let mut bad = audio_project();
    bad.assets[0].sha256 = "wrong".into();
    assert!(bad.validate().is_err());
    let mut bad = audio_project();
    if let SourceProvider::AudioRms {
        normalization_gain, ..
    } = &mut bad.source_bindings[0].provider
    {
        *normalization_gain = f64::INFINITY;
    }
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.markers[0].time_seconds = 12.1;
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.parameters[0].authored = envelope("bad", &[(0.0, 1.0), (13.0, 2.0)]);
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.parameters[0].authored = envelope("bad", &[(1.0, 1.0), (1.0, 2.0)]);
    assert!(bad.validate().is_err());
    let mut bad = authored_project();
    bad.routing.parameters[0].authored = Authored::Constant { value: f64::NAN };
    assert!(bad.validate().is_err());
}
