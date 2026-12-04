#[path = "support/legacy_map.rs"]
mod legacy_map;
use legacy_map::legacy_map_project;

use runtime_core::choreography_routing::Authored;
use runtime_core::project::{parse_json, parse_value, CompiledProject, Project};
use runtime_core::project_authoring::ProjectedNodeEdit;
use runtime_core::project_bezier::BezierCurve;
use runtime_core::project_bezier_authoring::{edit, view, BezierEdit};
use runtime_core::project_map_authoring::HandleSide;
use runtime_core::project_spline::SplineCoordinate;
use runtime_core::project_transport::AutomationClock;
use serde_json::json;

fn start(id: &str, coordinate: SplineCoordinate) -> CompiledProject {
    let compiled =
        CompiledProject::compile(Project::new("bezier-edits", "Control points", 4.0).unwrap())
            .unwrap();
    edit(
        &compiled,
        id,
        &BezierEdit::Convert {
            clock: AutomationClock::SongSeconds,
            coordinate,
            id_prefix: format!("{id}.node"),
        },
        None,
    )
    .unwrap()
}
fn curve(project: &CompiledProject, id: &str) -> BezierCurve {
    let (Authored::Bezier { bezier }, _) = project.project().authored_control(id).unwrap() else {
        panic!("expected Bézier")
    };
    bezier
}
fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 1e-11 * a.abs().max(b.abs()).max(1.0),
        "{a} != {b}"
    );
}

#[test]
fn control_edit_couples_slopes_with_independent_reach_and_serializes_exact_points() {
    let id = "color.brightness";
    let compiled = start(id, SplineCoordinate::Linear);
    let inserted = edit(
        &compiled,
        id,
        &BezierEdit::Insert {
            node_id: "middle".into(),
            time_seconds: 2.0,
            physical_value: None,
        },
        None,
    )
    .unwrap();
    let changed = edit(
        &inserted,
        id,
        &BezierEdit::Handle {
            node_id: "middle".into(),
            side: HandleSide::Outgoing,
            time_seconds: 2.45,
            physical_value: 0.425,
        },
        None,
    )
    .unwrap();
    let before = curve(&inserted, id);
    let after = curve(&changed, id);
    let n = &after.nodes[1];
    near(
        n.incoming.as_ref().unwrap().time,
        before.nodes[1].incoming.as_ref().unwrap().time,
    );
    near(
        (n.incoming.as_ref().unwrap().value - n.value)
            / (n.incoming.as_ref().unwrap().time - n.time),
        (n.outgoing.as_ref().unwrap().value - n.value)
            / (n.outgoing.as_ref().unwrap().time - n.time),
    );
    assert_eq!(
        curve(&inserted, id),
        before,
        "draft must not mutate its base"
    );
    let json = changed.project().to_json().unwrap();
    let restored = CompiledProject::compile(parse_json(&json).unwrap()).unwrap();
    assert_eq!(curve(&restored, id), after);
    for t in [0.0, 0.3, 1.7, 2.0, 2.8, 4.0] {
        assert_eq!(changed.authored(t).unwrap(), restored.authored(t).unwrap());
    }
    let projected = view(&changed, id).unwrap();
    assert_eq!(projected["handles"].as_array().unwrap().len(), 4);
    assert!(projected["handles"][0].get("derivative").is_none());
}

#[test]
fn moving_log_nodes_translates_authoring_values_and_time_together() {
    let id = "camera.zoom";
    let compiled = start(id, SplineCoordinate::NaturalLog);
    let before = curve(&compiled, id);
    let last = &before.nodes[1];
    let moved = edit(
        &compiled,
        id,
        &BezierEdit::Move {
            nodes: vec![ProjectedNodeEdit {
                id: last.id.clone(),
                time_seconds: 3.5,
                physical_value: 2.0,
            }],
        },
        None,
    )
    .unwrap();
    let after = curve(&moved, id);
    let end = &after.nodes[1];
    near(end.value, 2.0f64.ln());
    near(
        end.incoming.as_ref().unwrap().value - end.value,
        last.incoming.as_ref().unwrap().value - last.value,
    );
    near(
        end.incoming.as_ref().unwrap().time - end.time,
        last.incoming.as_ref().unwrap().time - last.time,
    );
    let score = edit(
        &moved,
        id,
        &BezierEdit::Convert {
            clock: AutomationClock::ScoreQuarterNotes,
            coordinate: SplineCoordinate::NaturalLog,
            id_prefix: "unused".into(),
        },
        None,
    )
    .unwrap();
    for t in [0.0, 1.0, 2.3, 3.5, 4.0] {
        near(
            moved.authored(t).unwrap()[id],
            score.authored(t).unwrap()[id],
        );
    }
}

#[test]
fn insertion_on_constant_uses_natural_geometry_and_deletion_clears_unused_controls() {
    let id = "camera.zoom";
    let compiled =
        CompiledProject::compile(Project::new("insert", "Insert", 4.0).unwrap()).unwrap();
    let inserted = edit(
        &compiled,
        id,
        &BezierEdit::Insert {
            node_id: "middle".into(),
            time_seconds: 2.0,
            physical_value: Some(1.5),
        },
        None,
    )
    .unwrap();
    let c = curve(&inserted, id);
    assert_eq!(c.coordinate, SplineCoordinate::NaturalLog);
    assert_eq!(c.nodes.len(), 3);
    let reduced = edit(
        &inserted,
        id,
        &BezierEdit::Delete {
            node_ids: vec![c.nodes[0].id.clone(), c.nodes[2].id.clone()],
        },
        None,
    )
    .unwrap();
    let remaining = curve(&reduced, id);
    assert_eq!(remaining.nodes.len(), 1);
    assert!(remaining.nodes[0].incoming.is_none() && remaining.nodes[0].outgoing.is_none());
    for t in [0.0, 1.0, 3.0, 4.0] {
        near(reduced.authored(t).unwrap()[id], 1.5);
    }
}

#[test]
fn invalid_drag_candidates_are_atomic_and_legacy_versions_cannot_smuggle_control_points() {
    let id = "color.brightness";
    let compiled = start(id, SplineCoordinate::Linear);
    let original = compiled.project().clone();
    let c = curve(&compiled, id);
    for (time, value) in [(0.0, 0.45), (3.8, 0.5), (1.0, 1000.0)] {
        assert!(edit(
            &compiled,
            id,
            &BezierEdit::Handle {
                node_id: c.nodes[0].id.clone(),
                side: HandleSide::Outgoing,
                time_seconds: time,
                physical_value: value
            },
            None
        )
        .is_err());
        assert_eq!(compiled.project(), &original);
    }
    let mut old = serde_json::to_value(&original).unwrap();
    old["routing"]["parameters"].as_array_mut().unwrap().retain(|parameter|
        parameter["id"] != runtime_core::project_registry::SHORE_PERMEABILITY);
    old["version"] = json!(3);
    old["engine_version"] = json!("fractalsync-project/3");
    old["instrument"]
        .as_object_mut()
        .unwrap()
        .remove("scale_twist_path");
    old["instrument"]["c_path"] =
        serde_json::to_value(runtime_core::project_map_path::MapPath::constant([
            -0.745, 0.186,
        ]))
        .unwrap();
    assert!(parse_value(old)
        .unwrap_err()
        .contains("requires native project v4"));
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/native_v3_map_reference.json")).unwrap();
    for field in ["incoming", "outgoing"] {
        let mut old = reference["project"].clone();
        old["instrument"]["c_path"]["nodes"][0][field] = serde_json::Value::Null;
        assert!(parse_value(old).is_err());
    }
}

#[test]
fn explicit_map_compatibility_edit_preserves_the_unedited_vector_component() {
    use runtime_core::project_map_authoring::{self, MapDerivative, MapEdit};
    use runtime_core::project_registry::MapComponent;
    let compiled =
        CompiledProject::compile(legacy_map_project("map-compat", "Compatibility", 2.0).unwrap())
            .unwrap();
    let authored = project_map_authoring::edit(
        &compiled,
        &MapEdit::Convert {
            axis: MapComponent::Real,
            id_prefix: "map".into(),
            clock: None,
        },
    )
    .unwrap();
    let id = authored.project().instrument.c_path.as_ref().unwrap().nodes[0]
        .id
        .clone();
    let shaped = project_map_authoring::edit(
        &authored,
        &MapEdit::Control {
            axis: MapComponent::Real,
            node_id: id.clone(),
            side: HandleSide::Outgoing,
            time_seconds: None,
            physical_value: None,
            c: Some([-0.74499, 0.18602]),
        },
    )
    .unwrap();
    let previous = shaped.map_path().unwrap().covariant_jet(0.0).unwrap();
    assert!(previous.velocity[1].abs() > 1e-6);
    let changed = project_map_authoring::edit(
        &shaped,
        &MapEdit::Handle {
            axis: MapComponent::Real,
            node_id: id,
            derivative: MapDerivative::Velocity,
            side: HandleSide::Outgoing,
            physical_value: Some(-0.745 + 1e-5),
            c: None,
        },
    )
    .unwrap();
    let path = changed.project().instrument.c_path.as_ref().unwrap();
    assert_eq!(path.version, "map-path/2");
    assert_eq!(
        path.nodes[0].jets.unwrap().velocity[1],
        previous.velocity[1]
    );
    let inspection = project_map_authoring::view(&shaped, MapComponent::Real).unwrap();
    assert!(
        inspection["nodes"][0].get("jets").is_none(),
        "control-point projections must not advertise invented zero jets"
    );
}

#[test]
fn unchanged_physical_and_clock_projections_preserve_exact_authored_controls() {
    let id = "camera.zoom";
    let mut project = start(id, SplineCoordinate::NaturalLog).project().clone();
    project.transport.tempo_changes[0].quarter_notes_per_minute = 137.0;
    let Authored::Bezier { bezier } = &mut project
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == id)
        .unwrap()
        .authored
    else {
        unreachable!()
    };
    bezier.time_coordinate = AutomationClock::ScoreQuarterNotes;
    bezier.nodes[0].time = 0.123456789;
    bezier.nodes[1].time = 8.23456789;
    for node in &mut bezier.nodes {
        node.value = 0.123456789;
        for handle in [&mut node.incoming, &mut node.outgoing]
            .into_iter()
            .flatten()
        {
            handle.value = node.value;
        }
    }
    bezier.nodes[0].outgoing.as_mut().unwrap().time = 2.123456789;
    bezier.nodes[1].incoming.as_mut().unwrap().time = 6.123456789;
    let compiled = CompiledProject::compile(project).unwrap();
    let before = curve(&compiled, id);
    let projected = view(&compiled, id).unwrap();
    let nodes = projected["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| ProjectedNodeEdit {
            id: n["id"].as_str().unwrap().into(),
            time_seconds: n["time_seconds"].as_f64().unwrap(),
            physical_value: n["physical_value"].as_f64().unwrap(),
        })
        .collect();
    let moved = edit(&compiled, id, &BezierEdit::Move { nodes }, None).unwrap();
    assert_eq!(curve(&moved, id), before);
    let handle = &projected["handles"][0];
    let unchanged = edit(
        &compiled,
        id,
        &BezierEdit::Handle {
            node_id: handle["node_id"].as_str().unwrap().into(),
            side: HandleSide::Outgoing,
            time_seconds: handle["time_seconds"].as_f64().unwrap(),
            physical_value: handle["physical_value"].as_f64().unwrap(),
        },
        None,
    )
    .unwrap();
    assert_eq!(curve(&unchanged, id), before);
}

#[test]
fn unchanged_map_projections_do_not_resolve_controls_again() {
    use runtime_core::project_map_authoring::{self, MapEdit, ProjectedEdit};
    use runtime_core::project_registry::MapComponent;
    let project = parse_json(include_str!(
        "../../examples/native-map-handles-project.fractalsync"
    ))
    .unwrap();
    let compiled = CompiledProject::compile(project).unwrap();
    let nodes = project_map_authoring::project_nodes(
        compiled.project(),
        compiled.transport(),
        MapComponent::Real,
    )
    .unwrap();
    let moved = project_map_authoring::edit(
        &compiled,
        &MapEdit::Move {
            axis: MapComponent::Real,
            nodes: nodes
                .into_iter()
                .map(|n| ProjectedEdit {
                    id: n.id,
                    time_seconds: n.time_seconds,
                    physical_value: n.physical_value,
                })
                .collect(),
        },
    )
    .unwrap();
    assert_eq!(moved.project(), compiled.project());
    let node = &compiled.project().instrument.c_path.as_ref().unwrap().nodes[1];
    let handle = node.outgoing.as_ref().unwrap();
    let unchanged = project_map_authoring::edit(
        &compiled,
        &MapEdit::Control {
            axis: MapComponent::Real,
            node_id: node.id.clone(),
            side: HandleSide::Outgoing,
            time_seconds: Some(handle.time),
            physical_value: None,
            c: Some(handle.c),
        },
    )
    .unwrap();
    assert_eq!(unchanged.project(), compiled.project());
}
