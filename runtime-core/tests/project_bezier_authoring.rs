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
    old["version"] = json!(3);
    old["engine_version"] = json!("fractalsync-project/3");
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
