use std::collections::BTreeMap;

use runtime_core::choreography_routing::{
    Authored, Bounds, Clock, Depth, Port, Provenance, Route, Semantic, SignalSample, Source, Unit,
};
use runtime_core::project::{
    parse_json, parse_value, CompiledProject, Project, SourceBinding, SourceProvider, ENGINE_VERSION,
    VERSION,
};
use runtime_core::project_map_path::MapPath;
use runtime_core::project_registry::{MapComponent, ParameterTarget};
use runtime_core::project_scale_twist::{self, CHART_VERSION};
use serde_json::{json, Value};

fn source(project: &mut Project, id: &str, value: f64) {
    project.routing.sources.push(Source {
        id: id.into(), label: id.into(), clock: Clock::SongSeconds,
        port: Port::Control { semantic: Semantic::NormalizedLevel, unit: Unit::NormalizedAmplitude,
            bounds: Bounds { min: 0.0, max: 1.0 } },
        provenance: Provenance::Unknown,
    });
    project.source_bindings.push(SourceBinding {
        source_id: id.into(), provider: SourceProvider::Authored { value: Authored::Constant { value } },
    });
}

fn route(id: &str, destination: &str, unit: Unit, depth: f64) -> Route {
    Route {
        id: id.into(), label: id.into(), source_id: "level".into(),
        parameter_id: destination.into(), weight_source_id: None,
        depth: Depth { parameter_id: format!("{id}.depth"), label: "Depth".into(), unit,
            bounds: Bounds { min: -0.1, max: 0.1 }, authored: Authored::Constant { value: depth } },
        bypassed: false, active_intervals: None, edit_policy: None,
    }
}

fn v4_reference() -> Value {
    serde_json::from_str(include_str!("fixtures/native_v4_map_reference.json")).unwrap()
}

#[test]
fn new_project_saves_one_spectral_surface_path_with_explicit_chart_and_clock() {
    let project = Project::new("v5", "Scale and Twist", 4.0).unwrap();
    assert_eq!(VERSION, 6);
    assert_eq!(project.engine_version, ENGINE_VERSION);
    assert!(project.instrument.c_path.is_none());
    let path = project.instrument.scale_twist_path.as_ref().unwrap();
    assert_eq!(path.version, "scale-twist-map-path/1");
    assert_eq!(path.chart, CHART_VERSION);
    assert_eq!(path.nodes.len(), 1);
    assert!(path.nodes[0].incoming.is_none());
    assert!(path.nodes[0].outgoing.is_none());
    let saved = project.to_json().unwrap();
    assert_eq!(parse_json(&saved).unwrap(), project);
    let value: Value = serde_json::from_str(&saved).unwrap();
    assert!(value["instrument"].get("c_path").is_none());
    assert!(value["instrument"]["scale_twist_path"]["nodes"][0].get("c").is_none());
    assert_eq!(project.routing.parameters.len(), 8);
    assert!(project.routing.parameters.iter().all(|p| !p.id.starts_with("julia.")));
    let compiled = CompiledProject::compile(project).unwrap();
    let first = compiled.evaluate(0.0, &BTreeMap::new()).unwrap();
    let last = compiled.evaluate(4.0, &BTreeMap::new()).unwrap();
    assert_eq!(first.parameters, last.parameters);
    assert_eq!(first.c_projection.as_ref().unwrap().authored, first.c_projection.as_ref().unwrap().resolved);
    assert!(first.scale_twist_projection.is_some());
}

#[test]
fn spectral_registry_is_one_shared_automation_with_typed_additive_signal_ports() {
    let project = Project::new("registry-v5", "Registry", 4.0).unwrap();
    let registry = project.registry();
    assert_eq!(registry.len(), 10);
    assert!(!registry.iter().any(|d| matches!(d.id.as_str(), "julia.seed_real" | "julia.seed_imag" | "julia.turn")));
    for (id, component, unit) in [
        ("julia.scale", MapComponent::Scale, Unit::Unitless),
        ("julia.twist", MapComponent::Twist, Unit::Radians),
    ] {
        let d = registry.iter().find(|d| d.id == id).unwrap();
        assert_eq!(d.target, ParameterTarget::MapProjection { component });
        assert!(d.automation_eligible && d.modulation_eligible);
        assert_eq!(d.unit, unit);
        assert_eq!(d.route_depth_unit, Some(unit));
        assert!(project.authored_control(id).is_err(), "no independent scalar baseline");
    }
}

#[test]
fn v4_migration_preserves_original_controls_routing_and_evaluated_bits() {
    let reference = v4_reference();
    assert_eq!(reference["source_commit"], "b4df4d3b3fb4d60e55934fe2084c196e140d23da");
    let original = reference["project"].clone();
    let project = parse_value(original.clone()).unwrap();
    assert_eq!(project.version, 6);
    assert!(project.instrument.scale_twist_path.is_none());
    assert_eq!(project.instrument, serde_json::from_value::<runtime_core::project::Instrument>(original["instrument"].clone()).unwrap());
    assert_eq!(project.routing, serde_json::from_value::<runtime_core::choreography_routing::Document>(original["routing"].clone()).unwrap());
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    for sample in reference["frames"].as_array().unwrap() {
        let time = sample["time_seconds"].as_f64().unwrap();
        let frame = compiled.evaluate(time, &BTreeMap::new()).unwrap();
        assert!(frame.scale_twist_projection.is_none());
        for (key, values) in [("authored_bits", &frame.authored), ("resolved_bits", &frame.parameters)] {
            for (axis, id) in ["julia.seed_real", "julia.seed_imag"].iter().enumerate() {
                let bits = u64::from_str_radix(sample[key][axis].as_str().unwrap(), 16).unwrap();
                if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                    assert_eq!(values[*id].to_bits(), bits, "{key} {id} at {time}");
                } else {
                    assert!((values[*id] - f64::from_bits(bits)).abs() < 1e-12);
                }
            }
        }
    }
    assert_eq!(parse_json(&project.to_json().unwrap()).unwrap(), project);
}

#[test]
fn previous_versions_reject_future_coordinate_fields_even_when_null() {
    for version in [2, 3, 4] {
        for field in [Value::Null, json!({"version":"scale-twist-map-path/1"})] {
            let mut value = v4_reference()["project"].clone();
            value["version"] = json!(version);
            value["engine_version"] = json!(format!("fractalsync-project/{version}"));
            value["instrument"]["scale_twist_path"] = field;
            assert!(parse_value(value).unwrap_err().contains("require native project v5"));
        }
    }
    let mut value = v4_reference()["project"].clone();
    value["engine_version"] = json!("fractalsync-project/5");
    assert!(parse_value(value).unwrap_err().contains("unsupported native v4 engine"));
}

#[test]
fn spectral_schema_rejects_competing_authorities_and_unknown_chart_versions() {
    let project = Project::new("ownership", "Ownership", 4.0).unwrap();
    let mut both = project.clone();
    both.instrument.c_path = Some(MapPath::constant_bezier([-0.745, 0.186]));
    assert!(both.validate().unwrap_err().contains("only one Map path"));
    for field in ["version", "chart"] {
        let mut value = serde_json::to_value(&project).unwrap();
        value["instrument"]["scale_twist_path"][field] = json!("future/999");
        assert!(parse_value(value).is_err());
    }
    let mut duplicate = project.clone();
    duplicate.routing.parameters.push(runtime_core::project_registry::scale_twist_descriptors()[0].parameter());
    assert!(duplicate.validate().is_err());
    let mut id_collision = project;
    id_collision.instrument.scale_twist_path.as_mut().unwrap().nodes[0].id = "julia.twist".into();
    assert!(id_collision.validate().unwrap_err().contains("duplicate persistent ID"));
}

#[test]
fn additive_stacks_and_renderer_use_the_same_finite_coordinate_composition() {
    let mut project = Project::new("finite-effects", "Signed coordinate stacks", 4.0).unwrap();
    source(&mut project, "level", 0.4);
    project.routing.routes = vec![
        route("c-scale", "julia.scale", Unit::Unitless, 0.01),
        route("b-twist", "julia.twist", Unit::Radians, -0.03),
        route("a-scale", "julia.scale", Unit::Unitless, -0.05),
    ];
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    let frame = compiled.evaluate(2.0, &BTreeMap::new()).unwrap();
    let w = frame.scale_twist_projection.as_ref().unwrap();
    assert!((w.resolved[0] - (w.authored[0] - 0.016)).abs() < 1e-15);
    assert!((w.resolved[1] - (w.authored[1] - 0.012)).abs() < 1e-15);
    assert_eq!(w.resolved_c, project_scale_twist::to_complex(w.resolved).unwrap());
    assert_eq!(frame.parameters["julia.seed_real"], w.resolved_c[0]);
    assert_eq!(frame.parameters["julia.seed_imag"], w.resolved_c[1]);
    for (index, id) in ["julia.scale", "julia.twist"].into_iter().enumerate() {
        let stack = &frame.parameter_stacks[id];
        assert_eq!(stack.authored, w.authored[index]);
        assert_eq!(stack.resolved, w.resolved[index]);
        assert_eq!(frame.authored[id], w.authored[index]);
        assert_eq!(frame.parameters[id], w.resolved[index]);
        assert_eq!(stack.layers.first().unwrap().before, stack.authored);
        assert_eq!(stack.layers.last().unwrap().after, stack.resolved);
    }
    assert_eq!(frame.parameter_stacks["julia.scale"].layers.len(), 2);
    assert_eq!(frame.parameter_stacks["julia.twist"].layers.len(), 1);
    project.routing.routes.reverse();
    let reversed = CompiledProject::compile(project).unwrap().evaluate(2.0, &BTreeMap::new()).unwrap();
    assert_eq!(frame, reversed);
}

#[test]
fn signal_units_and_coordinate_modes_cannot_be_silently_reinterpreted() {
    let mut project = Project::new("typed-effects", "Typed effects", 4.0).unwrap();
    source(&mut project, "level", 0.25);
    for (destination, wrong_unit) in [
        ("julia.scale", Unit::ComplexCoordinate),
        ("julia.twist", Unit::ComplexCoordinate),
        ("julia.scale", Unit::Radians),
        ("julia.twist", Unit::Unitless),
        ("julia.turn", Unit::ComplexCoordinate),
        ("julia.seed_real", Unit::ComplexCoordinate),
    ] {
        project.routing.routes = vec![route("typed-route", destination, wrong_unit, 0.01)];
        assert!(project.validate().is_err(), "{destination} {wrong_unit:?}");
    }
}

#[test]
fn chart_exit_is_explicit_and_bypass_keeps_the_authored_pose() {
    let mut project = Project::new("domain", "Chart boundary", 4.0).unwrap();
    source(&mut project, "level", 1.0);
    project.routing.routes = vec![route("too-much-scale", "julia.scale", Unit::Unitless, 0.1)];
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    assert!(compiled.authored(2.0).is_ok());
    let error = compiled.evaluate(2.0, &BTreeMap::new()).unwrap_err();
    assert!(error.contains("too-much-scale") && error.contains("Scale must be negative"));
    project.routing.routes[0].bypassed = true;
    let frame = CompiledProject::compile(project).unwrap().evaluate(2.0, &BTreeMap::new()).unwrap();
    let w = frame.scale_twist_projection.unwrap();
    assert_eq!(w.authored_c, w.resolved_c);
    assert_eq!(w.authored, w.resolved);
}

#[test]
fn audio_missing_silent_and_valid_samples_retain_existing_source_policy() {
    let mut project = Project::new("audio-effects", "RMS effects", 4.0).unwrap();
    source(&mut project, "level", 0.0);
    project.assets.push(runtime_core::project::Asset {
        id: "recording".into(), name: "recording.wav".into(), media_type: "audio/wav".into(),
        sha256: "a".repeat(64), byte_length: 1024, location: None,
    });
    project.source_bindings[0].provider = SourceProvider::AudioRms {
        asset_id: "recording".into(), band: runtime_core::project::Band::Low,
        low_hz: 180.0, high_hz: 1600.0, rms_window_seconds: 0.045,
        normalization_gain: 2.0, automation: BTreeMap::new(),
    };
    project.routing.routes = vec![route("rms-twist", "julia.twist", Unit::Radians, 0.02)];
    let compiled = CompiledProject::compile(project).unwrap();
    assert!(compiled.authored(2.0).unwrap().contains_key("julia.twist"));
    assert!(compiled.evaluate(2.0, &BTreeMap::new()).unwrap_err().contains("missing or invalid"));
    let frame = compiled.evaluate(2.0, &BTreeMap::from([("level".into(), SignalSample::Valid { value: 0.5 })])).unwrap();
    let w = frame.scale_twist_projection.unwrap();
    assert!((w.resolved[1] - w.authored[1] - 0.01).abs() < 1e-15);
}

#[test]
fn v4_migration_does_not_reserve_new_identifiers_in_the_legacy_namespace() {
    let mut value = v4_reference()["project"].clone();
    let old_id = value["routing"]["sources"][0]["id"].as_str().unwrap().to_owned();
    value["routing"]["sources"][0]["id"] = json!("julia.twist");
    for binding in value["source_bindings"].as_array_mut().unwrap() {
        if binding["source_id"] == old_id { binding["source_id"] = json!("julia.twist"); }
    }
    for route in value["routing"]["routes"].as_array_mut().unwrap() {
        if route["source_id"] == old_id { route["source_id"] = json!("julia.twist"); }
    }
    let project = parse_value(value).unwrap();
    assert!(!project.instrument.is_scale_twist());
    assert!(CompiledProject::compile(project).unwrap().evaluate(2.0, &BTreeMap::new()).is_ok());
}
