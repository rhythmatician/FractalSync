use runtime_core::project::{parse_json, CompiledProject, Project};
use runtime_core::project_map_authoring::{
    edit, project_handles, project_nodes, view, HandleSide, MapDerivative, MapEdit, ProjectedEdit,
};
use runtime_core::project_map_bezier::log_map;
use runtime_core::project_map_path::{MapControlPoint, MapNode, MapPath};
use runtime_core::project_registry::MapComponent;
use runtime_core::project_scale_twist::to_complex;
use runtime_core::project_scale_twist_path::ScaleTwistPath;
use runtime_core::project_transport::AutomationClock;

const C: [f64; 2] = [-0.745, 0.186];

fn project() -> CompiledProject {
    let mut project = Project::new("spectral-handles", "Scale and Twist controls", 6.0).unwrap();
    let mut path = MapPath::constant_bezier(C);
    path.geometry = project.instrument.scale_twist_path.as_ref().unwrap().geometry.clone();
    path.nodes[0].outgoing = Some(MapControlPoint { time: 0.6, c: C });
    let middle = [C[0] - 2e-5, C[1] + 3e-5];
    let end = [C[0] + 3e-5, C[1] + 2e-5];
    path.nodes.push(MapNode {
        id: "middle".into(),
        time: 2.0,
        c: middle,
        jets: None,
        incoming: Some(MapControlPoint {
            time: 1.5,
            c: middle,
        }),
        outgoing: Some(MapControlPoint {
            time: 2.8,
            c: middle,
        }),
    });
    path.nodes.push(MapNode {
        id: "end".into(),
        time: 6.0,
        c: end,
        jets: None,
        incoming: Some(MapControlPoint { time: 4.8, c: end }),
        outgoing: None,
    });
    project.instrument.c_path = None;
    project.instrument.scale_twist_path = Some(ScaleTwistPath::from_map_path(&path).unwrap());
    CompiledProject::compile(project).unwrap()
}

fn path(compiled: &CompiledProject) -> &ScaleTwistPath {
    compiled
        .project()
        .instrument
        .scale_twist_path
        .as_ref()
        .unwrap()
}

fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:.17e} != {b:.17e}, tolerance {tolerance:e}"
    );
}

#[test]
fn both_timeline_lanes_and_mandelbrot_controls_project_one_saved_path() {
    let compiled = project();
    let scale = project_nodes(
        compiled.project(),
        compiled.transport(),
        MapComponent::Scale,
    )
    .unwrap();
    let twist = project_nodes(
        compiled.project(),
        compiled.transport(),
        MapComponent::Twist,
    )
    .unwrap();
    for ((s, t), saved) in scale.iter().zip(&twist).zip(&path(&compiled).nodes) {
        assert_eq!(s.id, t.id);
        assert_eq!(s.c, t.c);
        assert_eq!(s.c, to_complex(saved.scale_twist).unwrap());
        assert_eq!(s.physical_value.to_bits(), saved.scale_twist[0].to_bits());
        assert_eq!(t.physical_value.to_bits(), saved.scale_twist[1].to_bits());
        assert_eq!(s.scale_twist, Some(saved.scale_twist));
    }
    let handles = project_handles(compiled.project(), compiled.transport()).unwrap();
    assert_eq!(handles.len(), 4);
    assert!(handles
        .iter()
        .all(|h| h.derivative.is_none() && h.scale_twist.is_some()));
    for h in handles {
        assert_eq!(to_complex(h.scale_twist.unwrap()).unwrap(), h.c);
    }
    let value = view(&compiled, MapComponent::Twist).unwrap();
    assert!(value["project"]["instrument"].get("c_path").is_none());
    assert!(value["c_path"].is_object());
    assert!(value["scale_twist_path"].is_object());
    assert_eq!(
        value["nodes"][1]["physical_value"],
        path(&compiled).nodes[1].scale_twist[1]
    );
}

#[test]
fn one_coordinate_node_edit_preserves_the_other_exactly() {
    let original = project();
    let before = path(&original).nodes[1].scale_twist;
    let new_scale = before[0] - 2e-6;
    let changed = edit(
        &original,
        &MapEdit::Move {
            axis: MapComponent::Scale,
            nodes: vec![ProjectedEdit {
                id: "middle".into(),
                time_seconds: 2.0,
                physical_value: new_scale,
            }],
        },
    )
    .unwrap();
    assert_eq!(
        path(&changed).nodes[1].scale_twist.map(f64::to_bits),
        [new_scale, before[1]].map(f64::to_bits)
    );
    assert_eq!(path(&original).nodes[1].scale_twist, before);
    for h in [
        &path(&changed).nodes[1].incoming,
        &path(&changed).nodes[1].outgoing,
    ]
    .into_iter()
    .flatten()
    {
        assert_eq!(h.scale_twist, path(&changed).nodes[1].scale_twist);
    }
    assert!(changed.project().instrument.c_path.is_none());
    let changed_c = changed.authored_c(2.0).unwrap();
    let expected = to_complex([new_scale, before[1]]).unwrap();
    for axis in 0..2 {
        near(changed_c[axis], expected[axis], 1e-14);
    }
}

#[test]
fn spectral_handle_edit_keeps_the_other_coordinate_and_intrinsic_velocity_coupling() {
    let original = project();
    let before = path(&original).nodes[1]
        .outgoing
        .as_ref()
        .unwrap()
        .scale_twist;
    let new_twist = before[1] + 1e-6;
    let changed = edit(
        &original,
        &MapEdit::Control {
            axis: MapComponent::Twist,
            node_id: "middle".into(),
            side: HandleSide::Outgoing,
            time_seconds: Some(2.75),
            physical_value: Some(new_twist),
            c: None,
        },
    )
    .unwrap();
    let saved = path(&changed).nodes[1].outgoing.as_ref().unwrap();
    assert_eq!(
        saved.scale_twist.map(f64::to_bits),
        [before[0], new_twist].map(f64::to_bits)
    );
    assert_eq!(saved.time, 2.75);
    let map = changed.project().instrument.map_path().unwrap().unwrap();
    let node = &map.nodes[1];
    let incoming = node.incoming.as_ref().unwrap();
    let outgoing = node.outgoing.as_ref().unwrap();
    let left = log_map(node.c, incoming.c, &map.geometry).unwrap();
    let right = log_map(node.c, outgoing.c, &map.geometry).unwrap();
    for axis in 0..2 {
        near(
            left[axis] / (incoming.time - node.time),
            right[axis] / (outgoing.time - node.time),
            3e-9,
        );
    }
}

#[test]
fn projected_noops_in_a_score_clock_preserve_every_saved_bit() {
    let original = project();
    let original = edit(
        &original,
        &MapEdit::Convert {
            axis: MapComponent::Scale,
            id_prefix: "ignored".into(),
            clock: Some(AutomationClock::ScoreQuarterNotes),
        },
    )
    .unwrap();
    for axis in [MapComponent::Scale, MapComponent::Twist] {
        let nodes = project_nodes(original.project(), original.transport(), axis).unwrap();
        let changed = edit(
            &original,
            &MapEdit::Move {
                axis,
                nodes: nodes
                    .iter()
                    .map(|n| ProjectedEdit {
                        id: n.id.clone(),
                        time_seconds: n.time_seconds,
                        physical_value: n.physical_value,
                    })
                    .collect(),
            },
        )
        .unwrap();
        assert_eq!(changed.project(), original.project());
        let h = project_handles(original.project(), original.transport())
            .unwrap()
            .into_iter()
            .find(|h| h.node_id == "middle" && h.side == HandleSide::Outgoing)
            .unwrap();
        let changed = edit(
            &original,
            &MapEdit::Control {
                axis,
                node_id: h.node_id.clone(),
                side: h.side,
                time_seconds: Some(h.time_seconds),
                physical_value: Some(h.scale_twist.unwrap()[axis.index()]),
                c: None,
            },
        )
        .unwrap();
        assert_eq!(changed.project(), original.project());
    }
}

#[test]
fn mandelbrot_node_drag_uses_the_same_saved_coordinates_and_round_trips() {
    let original = project();
    let c = [-0.745021, 0.186029];
    let changed = edit(
        &original,
        &MapEdit::MovePoint {
            axis: MapComponent::Scale,
            node_id: "middle".into(),
            c,
        },
    )
    .unwrap();
    let saved_c = to_complex(path(&changed).nodes[1].scale_twist).unwrap();
    for axis in 0..2 {
        near(saved_c[axis], c[axis], 1e-14);
    }
    let saved = changed.project().to_json().unwrap();
    let reloaded = CompiledProject::compile(parse_json(&saved).unwrap()).unwrap();
    assert_eq!(changed.project(), reloaded.project());
    for t in [0.0, 1.0, 2.0, 2.4, 5.0, 6.0] {
        assert_eq!(
            changed.authored_c(t).unwrap(),
            reloaded.authored_c(t).unwrap()
        );
        let frame = reloaded.evaluate(t, &Default::default()).unwrap();
        let w = frame.scale_twist_projection.as_ref().unwrap();
        let c_projection = frame.c_projection.as_ref().unwrap();
        assert_eq!(w.authored_c, reloaded.authored_c(t).unwrap());
        assert_eq!(c_projection.authored, w.authored_c);
        assert_eq!(c_projection.resolved, w.resolved_c);
        for (axis, id) in ["julia.scale", "julia.twist"].into_iter().enumerate() {
            assert_eq!(frame.authored[id], w.authored[axis]);
            assert_eq!(frame.parameters[id], w.resolved[axis]);
            assert_eq!(frame.parameter_stacks[id].authored, w.authored[axis]);
            assert_eq!(frame.parameter_stacks[id].resolved, w.resolved[axis]);
        }
    }
}

#[test]
fn chart_exits_and_legacy_derivative_edits_are_transactionally_rejected() {
    let original = project();
    let snapshot = original.project().clone();
    let error = edit(
        &original,
        &MapEdit::Move {
            axis: MapComponent::Scale,
            nodes: vec![ProjectedEdit {
                id: "middle".into(),
                time_seconds: 2.0,
                physical_value: 0.1,
            }],
        },
    )
    .unwrap_err();
    assert!(error.contains("Scale must be negative"));
    let error = edit(
        &original,
        &MapEdit::Control {
            axis: MapComponent::Twist,
            node_id: "middle".into(),
            side: HandleSide::Outgoing,
            time_seconds: None,
            physical_value: Some(0.0),
            c: None,
        },
    )
    .unwrap_err();
    assert!(error.contains("continuous lift"));
    assert!(edit(
        &original,
        &MapEdit::Jet {
            axis: MapComponent::Scale,
            node_id: "middle".into(),
            derivative: MapDerivative::Velocity,
            value: [0.0; 2]
        }
    )
    .unwrap_err()
    .contains("control points"));
    assert_eq!(original.project(), &snapshot);
}

#[test]
fn coordinate_conversion_is_explicit_and_does_not_relabel_legacy_route_depths() {
    let spectral = project();
    let mut legacy = spectral.project().clone();
    legacy.instrument.c_path = legacy.instrument.map_path().unwrap();
    legacy.instrument.scale_twist_path = None;
    let legacy = CompiledProject::compile(legacy).unwrap();
    let converted = edit(
        &legacy,
        &MapEdit::ConvertCoordinates {
            axis: MapComponent::Scale,
        },
    )
    .unwrap();
    assert!(converted.project().instrument.is_scale_twist());
    assert!(legacy.project().instrument.scale_twist_path.is_none());
    for t in [0.0, 0.5, 2.0, 4.0, 6.0] {
        let a = legacy.authored_c(t).unwrap();
        let b = converted.authored_c(t).unwrap();
        for axis in 0..2 {
            near(a[axis], b[axis], 3e-10);
        }
    }
    let routed = parse_json(include_str!(
        "../../examples/native-map-handles-project.fractalsync"
    ))
    .unwrap();
    let routed = CompiledProject::compile(routed).unwrap();
    let before = routed.project().clone();
    let error = edit(
        &routed,
        &MapEdit::ConvertCoordinates {
            axis: MapComponent::Scale,
        },
    )
    .unwrap_err();
    assert!(error.contains("complex-coordinate depths"));
    assert_eq!(routed.project(), &before);
}

#[test]
fn adding_anchors_to_a_constant_path_keeps_its_exact_constant_geometry() {
    let mut document = Project::new("constant", "Constant surface", 6.0).unwrap();
    document.instrument.scale_twist_path.as_mut().unwrap().nodes[0].scale_twist = [-0.1, -3.1];
    let original = CompiledProject::compile(document).unwrap();
    let w = path(&original).nodes[0].scale_twist;
    let c = original.authored_c(0.0).unwrap();
    let editable = edit(
        &original,
        &MapEdit::Convert {
            axis: MapComponent::Scale,
            id_prefix: "new".into(),
            clock: None,
        },
    )
    .unwrap();
    for n in &path(&editable).nodes {
        assert_eq!(n.scale_twist, w);
        for h in [&n.incoming, &n.outgoing].into_iter().flatten() {
            assert_eq!(h.scale_twist, w);
        }
    }
    let inserted = edit(
        &editable,
        &MapEdit::Insert {
            axis: MapComponent::Twist,
            node_id: "middle".into(),
            time_seconds: 3.0,
            physical_value: Some(w[1]),
        },
    )
    .unwrap();
    for n in &path(&inserted).nodes {
        assert_eq!(n.scale_twist, w);
        for h in [&n.incoming, &n.outgoing].into_iter().flatten() {
            assert_eq!(h.scale_twist, w);
        }
    }
    for t in [0.0, 0.1, 2.0, 3.0, 5.0, 6.0] {
        assert_eq!(inserted.authored_c(t).unwrap(), c);
    }
    let new_scale = -0.2;
    let changed = edit(
        &inserted,
        &MapEdit::Constant {
            axis: MapComponent::Scale,
            value: new_scale,
            time_seconds: 3.1,
        },
    )
    .unwrap();
    assert_eq!(path(&changed).nodes.len(), 1);
    assert_eq!(path(&changed).nodes[0].scale_twist, [new_scale, w[1]]);
    assert!(path(&changed).nodes[0].incoming.is_none());
    assert!(path(&changed).nodes[0].outgoing.is_none());
}
