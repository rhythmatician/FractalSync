#[path = "support/legacy_map.rs"]
mod legacy_map;
use legacy_map::legacy_map_project;

use std::collections::BTreeMap;

use runtime_core::choreography_routing::Document;
use runtime_core::project::{
    parse_json, parse_value, CompiledProject, SourceBinding, ENGINE_VERSION, VERSION,
};
use runtime_core::project_map_path::{MapJets, MapPath};
use serde_json::{json, Value};

fn v3_reference() -> Value {
    serde_json::from_str(include_str!("fixtures/native_v3_map_reference.json")).unwrap()
}

#[test]
fn retained_v4_map_representation_owns_control_points_without_saved_derivative_controls() {
    let project = legacy_map_project("free-jets", "Free Map derivatives", 1.0).unwrap();
    assert_eq!(VERSION, 7);
    assert_eq!(project.version, VERSION);
    assert_eq!(project.engine_version, ENGINE_VERSION);
    let path = project.instrument.c_path.as_ref().unwrap();
    assert_eq!(path.version, "map-path/3");
    assert_eq!(path.nodes.len(), 1);
    assert_eq!(path.nodes[0].jets, None);
    assert_eq!(path.nodes[0].incoming, None);
    assert_eq!(path.nodes[0].outgoing, None);
    let restored = parse_json(&project.to_json().unwrap()).unwrap();
    assert_eq!(restored, project);
    let saved = serde_json::to_value(&restored).unwrap();
    assert!(saved["instrument"]["c_path"]["nodes"][0]
        .get("jets")
        .is_none());
    assert_eq!(project.routing.parameters.len(), 7);
    assert!(!project
        .routing
        .parameters
        .iter()
        .any(|p| p.id.starts_with("julia.")));
}

#[test]
fn v3_map_migration_retains_its_old_representation_and_prechange_execution() {
    // Captured from the v3 executable before introducing /2. Do not regenerate
    // this from the new evaluator: it protects the old authored trajectory.
    let reference = v3_reference();
    assert_eq!(reference["engine_version"], "fractalsync-project/3");
    assert_eq!(
        reference["source_commit"],
        "d9f6978049b773028094b19e9b74f5b201a9ed12"
    );
    let original = reference["project"].clone();
    let migrated = parse_value(original.clone()).unwrap();
    assert_eq!(migrated.version, VERSION);
    assert_eq!(migrated.engine_version, ENGINE_VERSION);
    let path = migrated.instrument.c_path.as_ref().unwrap();
    assert_eq!(path.version, "map-path/1");
    assert!(path.nodes.iter().all(|node| node.jets.is_none()));
    assert_eq!(
        path,
        &serde_json::from_value::<MapPath>(original["instrument"]["c_path"].clone()).unwrap()
    );
    assert_eq!(
        migrated.routing,
        serde_json::from_value::<Document>(original["routing"].clone()).unwrap()
    );
    assert_eq!(
        migrated.source_bindings,
        serde_json::from_value::<Vec<SourceBinding>>(original["source_bindings"].clone()).unwrap()
    );
    let compiled = CompiledProject::compile(migrated.clone()).unwrap();
    for sample in reference["frames"].as_array().unwrap() {
        let time = sample["time_seconds"].as_f64().unwrap();
        let frame = compiled.evaluate(time, &BTreeMap::new()).unwrap();
        for (key, values) in [
            ("authored_bits", &frame.authored),
            ("resolved_bits", &frame.parameters),
        ] {
            for (axis, id) in ["julia.seed_real", "julia.seed_imag"].iter().enumerate() {
                let expected_bits =
                    u64::from_str_radix(sample[key][axis].as_str().unwrap(), 16).unwrap();
                let actual = values[*id];
                if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                    assert_eq!(actual.to_bits(), expected_bits, "{key} {id} at {time}");
                } else {
                    // The reference was captured on Linux x86_64. Cross-platform
                    // libm bit identity is not part of the existing engine contract.
                    assert!(
                        (actual - f64::from_bits(expected_bits)).abs() < 1e-12,
                        "{key} {id} at {time}"
                    );
                }
            }
        }
    }
    let saved = migrated.to_json().unwrap();
    let reopened = parse_json(&saved).unwrap();
    assert_eq!(reopened, migrated);
    assert_eq!(
        reopened.instrument.c_path.as_ref().unwrap().version,
        "map-path/1"
    );
}

#[test]
fn v3_cartesian_projects_remain_cartesian_without_inventing_map_nodes() {
    let mut legacy: Value = serde_json::from_str(include_str!(
        "../../examples/native-musical-project.fractalsync"
    ))
    .unwrap();
    // v3 allowed the unchanged legacy Cartesian representation.
    legacy["version"] = json!(3);
    legacy["engine_version"] = json!("fractalsync-project/3");
    let project = parse_value(legacy.clone()).unwrap();
    assert_eq!(project.version, VERSION);
    assert!(project.instrument.c_path.is_none());
    assert_eq!(
        project.routing,
        serde_json::from_value::<Document>(legacy["routing"].clone()).unwrap()
    );
    assert_eq!(project.routing.parameters.len(), 9);
    CompiledProject::compile(project).unwrap();
}

#[test]
fn v3_cannot_smuggle_new_jet_semantics_through_migration() {
    let original = v3_reference()["project"].clone();
    let mut future = original.clone();
    future["instrument"]["c_path"]["version"] = json!("map-path/2");
    for node in future["instrument"]["c_path"]["nodes"]
        .as_array_mut()
        .unwrap()
    {
        node["jets"] = serde_json::to_value(MapJets::default()).unwrap();
    }
    assert!(parse_value(future).is_err());
    for jets in [
        Value::Null,
        serde_json::to_value(MapJets::default()).unwrap(),
    ] {
        let mut changed = original.clone();
        changed["instrument"]["c_path"]["nodes"][0]["jets"] = jets;
        assert!(parse_value(changed).is_err());
    }
    let mut wrong_engine = original.clone();
    wrong_engine["engine_version"] = json!(ENGINE_VERSION);
    assert!(parse_value(wrong_engine).is_err());
    let mut unknown = original;
    unknown["instrument"]["c_path"]["unprocessed_evidence"] = json!({});
    assert!(parse_value(unknown).is_err());
}

#[test]
fn v4_jet_schema_requires_complete_finite_vectors_and_matching_path_version() {
    let mut project = legacy_map_project("shape", "Jet shape", 1.0).unwrap();
    project.instrument.c_path = Some(MapPath::constant_free([-0.745, 0.186]));
    let mut original = serde_json::to_value(project).unwrap();
    original["version"] = json!(4);
    original["engine_version"] = json!("fractalsync-project/4");
    parse_value(original.clone()).expect("the unchanged v4 free-jet fixture remains valid");
    let mut missing = original.clone();
    missing["instrument"]["c_path"]["nodes"][0]
        .as_object_mut()
        .unwrap()
        .remove("jets");
    assert!(parse_value(missing).is_err());
    let mut short_vector = original.clone();
    short_vector["instrument"]["c_path"]["nodes"][0]["jets"]["velocity"] = json!([0.0]);
    assert!(parse_value(short_vector).is_err());
    let mut split_sides = original.clone();
    split_sides["instrument"]["c_path"]["nodes"][0]["jets"]["incoming_velocity"] =
        json!([0.0, 0.0]);
    assert!(parse_value(split_sides).is_err());
    let mut wrong_path = original;
    wrong_path["instrument"]["c_path"]["version"] = json!("map-path/1");
    assert!(parse_value(wrong_path).is_err());
    let mut nonfinite = legacy_map_project("nonfinite", "Nonfinite jet", 1.0).unwrap();
    nonfinite.instrument.c_path = Some(MapPath::constant_free([-0.745, 0.186]));
    nonfinite.instrument.c_path.as_mut().unwrap().nodes[0]
        .jets
        .as_mut()
        .unwrap()
        .jerk[1] = f64::INFINITY;
    assert!(nonfinite.validate().is_err());
    assert!(nonfinite.to_json().is_err());
}
