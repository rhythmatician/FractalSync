#[path = "support/legacy_map.rs"]
mod legacy_map;
use legacy_map::legacy_map_project;

use runtime_core::project::{parse_json, CompiledProject, Project};
use runtime_core::project_map_authoring::{
    edit, project_handles, project_nodes, HandleSide, MapDerivative, MapEdit, ProjectedEdit,
    ProjectedHandle,
};
use runtime_core::project_map_path::{MapJets, MapNode, MapPath};
use runtime_core::project_map_spline::covariant_to_coordinate;
use runtime_core::project_registry::MapComponent;
use runtime_core::project_transport::{AutomationClock, TempoChange};

const C: [f64; 2] = [-0.745, 0.186];

fn free_jets() -> MapJets {
    MapJets {
        velocity: [4e-5, -3e-5],
        acceleration: [2e-5, 1e-5],
        jerk: [-8e-6, 6e-6],
    }
}

fn project_with_shared_node() -> Project {
    let mut project = legacy_map_project("shared-jets", "Shared Map derivatives", 6.0).unwrap();
    project.instrument.c_path = Some(MapPath::constant_free(C));
    project.instrument.c_path.as_mut().unwrap().nodes = vec![
        MapNode {
            id: "start".into(),
            time: 0.0,
            c: C,
            jets: Some(MapJets::default()),
            incoming: None,
            outgoing: None,
        },
        MapNode {
            id: "middle".into(),
            time: 2.0,
            c: [C[0] - 2e-5, C[1] + 3e-5],
            jets: Some(free_jets()),
            incoming: None,
            outgoing: None,
        },
        MapNode {
            id: "end".into(),
            time: 6.0,
            c: [C[0] + 3e-5, C[1] + 2e-5],
            jets: Some(MapJets::default()),
            incoming: None,
            outgoing: None,
        },
    ];
    project
}

fn path(compiled: &CompiledProject) -> &MapPath {
    compiled.project().instrument.c_path.as_ref().unwrap()
}

fn vector(jets: MapJets, derivative: MapDerivative) -> [f64; 2] {
    match derivative {
        MapDerivative::Velocity => jets.velocity,
        MapDerivative::Acceleration => jets.acceleration,
        MapDerivative::Jerk => jets.jerk,
    }
}

fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:.17e} != {b:.17e}; error {:.3e}, tolerance {tolerance:.3e}",
        (a - b).abs()
    );
}

fn near_vector(a: [f64; 2], b: [f64; 2], tolerance: f64) {
    for axis in 0..2 {
        near(a[axis], b[axis], tolerance);
    }
}

fn handle<'a>(
    handles: &'a [ProjectedHandle],
    node: &str,
    derivative: MapDerivative,
    side: HandleSide,
) -> &'a ProjectedHandle {
    handles
        .iter()
        .find(|handle| {
            handle.node_id == node && handle.derivative == Some(derivative) && handle.side == side
        })
        .unwrap()
}

fn assert_cartesian_join(compiled: &CompiledProject, time: f64, jets: MapJets) {
    let curve = compiled.map_path().unwrap();
    let c = curve.evaluate(time).unwrap();
    let expected = covariant_to_coordinate(c, jets, &path(compiled).geometry).unwrap();
    let at = curve.coordinate_jet(time).unwrap();
    for axis in 0..2 {
        for order in 0..4 {
            near(at[axis][order], expected[axis][order], 1e-12);
        }
    }
    // Verify both actual polynomial limits approach the same physical-clock
    // jet. A check only at the anchor could miss a discontinuous snap there.
    for sign in [-1.0, 1.0] {
        let coarse = curve.coordinate_jet(time + sign * 1e-5).unwrap();
        let fine = curve.coordinate_jet(time + sign * 1e-6).unwrap();
        for axis in 0..2 {
            for order in 0..4 {
                let coarse_error = (coarse[axis][order] - expected[axis][order]).abs();
                let fine_error = (fine[axis][order] - expected[axis][order]).abs();
                assert!(
                    fine_error <= 0.15 * coarse_error + 1e-12,
                    "axis {axis}, order {order}, side {sign}: limits do not converge: {coarse_error:e} -> {fine_error:e}"
                );
                near(fine[axis][order], expected[axis][order], 2e-8);
            }
        }
    }
}

#[test]
fn first_derivative_edit_explicitly_converts_v1_and_preserves_node_identity() {
    let mut project = project_with_shared_node();
    let old_path = project.instrument.c_path.as_mut().unwrap();
    old_path.version = "map-path/1".into();
    for node in &mut old_path.nodes {
        node.jets = None;
    }
    let original = CompiledProject::compile(project).unwrap();
    let original_json = original.project().to_json().unwrap();
    let old_sample = original.authored_c(0.75).unwrap();
    let mut changed = edit(
        &original,
        &MapEdit::Inspect {
            axis: MapComponent::Real,
        },
    )
    .unwrap();
    assert_eq!(path(&changed).version, "map-path/1");
    for derivative in [
        MapDerivative::Velocity,
        MapDerivative::Acceleration,
        MapDerivative::Jerk,
    ] {
        changed = edit(
            &changed,
            &MapEdit::Jet {
                axis: MapComponent::Real,
                node_id: "middle".into(),
                derivative,
                value: vector(free_jets(), derivative),
            },
        )
        .unwrap();
    }
    assert_eq!(path(&changed).version, "map-path/2");
    for (before, after) in path(&original).nodes.iter().zip(&path(&changed).nodes) {
        assert_eq!(
            (&before.id, before.time, before.c),
            (&after.id, after.time, after.c)
        );
        assert_eq!(
            after.jets,
            Some(if before.id == "middle" {
                free_jets()
            } else {
                MapJets::default()
            })
        );
    }
    assert_eq!(original.project().to_json().unwrap(), original_json);
    assert_eq!(original.authored_c(0.75).unwrap(), old_sample);
    let reopened = parse_json(&changed.project().to_json().unwrap()).unwrap();
    assert_eq!(reopened, *changed.project());
    let stopped = edit(
        &changed,
        &MapEdit::Stop {
            axis: MapComponent::Imag,
            node_id: "middle".into(),
        },
    )
    .unwrap();
    assert_eq!(path(&stopped).version, "map-path/2");
    assert_eq!(path(&stopped).nodes[1].jets, Some(MapJets::default()));
}

#[test]
fn both_sides_and_both_lanes_project_one_shared_covariant_jet() {
    let compiled = CompiledProject::compile(project_with_shared_node()).unwrap();
    let real = project_nodes(compiled.project(), compiled.transport(), MapComponent::Real).unwrap();
    let imag = project_nodes(compiled.project(), compiled.transport(), MapComponent::Imag).unwrap();
    for (re, im) in real.iter().zip(&imag) {
        assert_eq!(
            (&re.id, re.time, re.c, re.jets),
            (&im.id, im.time, im.c, im.jets)
        );
        assert_eq!(re.physical_value, re.c[0]);
        assert_eq!(im.physical_value, im.c[1]);
    }
    let handles = project_handles(compiled.project(), compiled.transport()).unwrap();
    assert_eq!(handles.len(), 12);
    assert!(handles
        .iter()
        .filter(|h| h.node_id == "start")
        .all(|h| h.side == HandleSide::Outgoing));
    assert!(handles
        .iter()
        .filter(|h| h.node_id == "end")
        .all(|h| h.side == HandleSide::Incoming));
    let node = &path(&compiled).nodes[1];
    for (order, derivative) in [
        MapDerivative::Velocity,
        MapDerivative::Acceleration,
        MapDerivative::Jerk,
    ]
    .iter()
    .enumerate()
    {
        let factorial = [1.0, 2.0, 6.0][order];
        for (side, h) in [
            (HandleSide::Incoming, -2.0 / 3.0),
            (HandleSide::Outgoing, 4.0 / 3.0),
        ] {
            let projected = handle(&handles, "middle", *derivative, side);
            near(projected.clock_offset, h, 1e-15);
            near(projected.time_seconds, node.time + h, 1e-15);
            let factor = h.powi((order + 1) as i32) / factorial;
            for axis in 0..2 {
                near(
                    projected.c[axis],
                    node.c[axis] + factor * vector(free_jets(), *derivative)[axis],
                    1e-15,
                );
            }
        }
        // A timeline projection edits one component; the other component and
        // both other derivative orders remain authoritative and unchanged.
        let old = handle(&handles, "middle", *derivative, HandleSide::Incoming);
        let changed = edit(
            &compiled,
            &MapEdit::Handle {
                axis: MapComponent::Real,
                node_id: "middle".into(),
                derivative: *derivative,
                side: HandleSide::Incoming,
                physical_value: Some(old.c[0] + 1e-6),
                c: None,
            },
        )
        .unwrap();
        let changed_jets = path(&changed).nodes[1].jets.unwrap();
        let expected_re =
            (old.c[0] + 1e-6 - node.c[0]) / (old.clock_offset.powi((order + 1) as i32) / factorial);
        near(vector(changed_jets, *derivative)[0], expected_re, 1e-15);
        assert_eq!(
            vector(changed_jets, *derivative)[1],
            vector(free_jets(), *derivative)[1]
        );
        for other in [
            MapDerivative::Velocity,
            MapDerivative::Acceleration,
            MapDerivative::Jerk,
        ] {
            if other != *derivative {
                assert_eq!(vector(changed_jets, other), vector(free_jets(), other));
            }
        }
        // A 2D Map control is the identical derivative, with both components
        // reversible from the returned endpoint and signed clock scale.
        let map_changed = edit(
            &compiled,
            &MapEdit::Handle {
                axis: MapComponent::Imag,
                node_id: "middle".into(),
                derivative: *derivative,
                side: HandleSide::Outgoing,
                physical_value: None,
                c: Some(handle(&handles, "middle", *derivative, HandleSide::Outgoing).c),
            },
        )
        .unwrap();
        near_vector(
            vector(path(&map_changed).nodes[1].jets.unwrap(), *derivative),
            vector(free_jets(), *derivative),
            1e-15,
        );
    }
}

#[test]
fn unequal_duration_spans_have_one_shared_cartesian_c3_boundary() {
    let compiled = CompiledProject::compile(project_with_shared_node()).unwrap();
    assert_cartesian_join(&compiled, 2.0, free_jets());
    let actual = compiled.map_path().unwrap().covariant_jet(2.0).unwrap();
    for derivative in [
        MapDerivative::Velocity,
        MapDerivative::Acceleration,
        MapDerivative::Jerk,
    ] {
        near_vector(
            vector(actual, derivative),
            vector(free_jets(), derivative),
            1e-12,
        );
    }
}

#[test]
fn nonzero_outer_jets_continue_to_both_finite_project_boundaries() {
    let mut project = legacy_map_project("tails", "Finite intrinsic continuation", 5.0).unwrap();
    project.instrument.c_path = Some(MapPath::constant_free(C));
    let node = &mut project.instrument.c_path.as_mut().unwrap().nodes[0];
    node.time = 2.0;
    node.jets = Some(free_jets());
    let compiled = CompiledProject::compile(project.clone()).unwrap();
    assert_cartesian_join(&compiled, 2.0, free_jets());
    assert_ne!(compiled.authored_c(0.0).unwrap(), C);
    assert_ne!(compiled.authored_c(5.0).unwrap(), C);
    let cart = compiled.map_path().unwrap().coordinate_jet(2.0).unwrap();
    for offset in [-0.001_f64, 0.001] {
        let actual = compiled.authored_c(2.0 + offset).unwrap();
        for axis in 0..2 {
            let local_taylor = cart[axis][0]
                + offset * cart[axis][1]
                + offset.powi(2) * cart[axis][2] / 2.0
                + offset.powi(3) * cart[axis][3] / 6.0;
            near(actual[axis], local_taylor, 1e-11);
        }
    }
    project.instrument.c_path.as_mut().unwrap().nodes[0].jets = Some(MapJets::default());
    let held = CompiledProject::compile(project).unwrap();
    for time in [0.0, 1.0, 2.0, 4.0, 5.0] {
        assert_eq!(held.authored_c(time).unwrap(), C);
        assert_eq!(
            held.map_path().unwrap().covariant_jet(time).unwrap(),
            MapJets::default()
        );
    }
}

#[test]
fn clock_conversion_scales_each_derivative_order_and_preserves_displayed_handles() {
    let seconds = CompiledProject::compile(project_with_shared_node()).unwrap();
    let before_handles = project_handles(seconds.project(), seconds.transport()).unwrap();
    let score = edit(
        &seconds,
        &MapEdit::Convert {
            axis: MapComponent::Real,
            id_prefix: "score".into(),
            clock: Some(AutomationClock::ScoreQuarterNotes),
        },
    )
    .unwrap();
    assert_eq!(
        path(&score).time_coordinate,
        AutomationClock::ScoreQuarterNotes
    );
    for (before, after) in path(&seconds).nodes.iter().zip(&path(&score).nodes) {
        assert_eq!(after.time, 2.0 * before.time);
        assert_eq!(after.c, before.c);
        let before_jets = before.jets.unwrap();
        let after_jets = after.jets.unwrap();
        near_vector(
            after_jets.velocity,
            before_jets.velocity.map(|v| v / 2.0),
            1e-15,
        );
        near_vector(
            after_jets.acceleration,
            before_jets.acceleration.map(|v| v / 4.0),
            1e-15,
        );
        near_vector(after_jets.jerk, before_jets.jerk.map(|v| v / 8.0), 1e-15);
    }
    let after_handles = project_handles(score.project(), score.transport()).unwrap();
    for (before, after) in before_handles.iter().zip(&after_handles) {
        assert_eq!(
            (&before.node_id, before.derivative, before.side),
            (&after.node_id, after.derivative, after.side)
        );
        near(before.time_seconds, after.time_seconds, 1e-15);
        near_vector(before.c, after.c, 1e-15);
        near(after.clock_offset, 2.0 * before.clock_offset, 1e-15);
    }
    for time in [0.0, 0.7, 1.9, 2.0, 2.1, 4.7, 6.0] {
        near_vector(
            seconds.authored_c(time).unwrap(),
            score.authored_c(time).unwrap(),
            2e-10,
        );
    }
    let restored = edit(
        &score,
        &MapEdit::Convert {
            axis: MapComponent::Real,
            id_prefix: "seconds".into(),
            clock: Some(AutomationClock::SongSeconds),
        },
    )
    .unwrap();
    assert_eq!(path(&restored), path(&seconds));
}

#[test]
fn retiming_changes_influence_width_without_rescaling_persisted_jets_or_reusing_stale_spans() {
    let original = CompiledProject::compile(project_with_shared_node()).unwrap();
    let moved = edit(
        &original,
        &MapEdit::Move {
            axis: MapComponent::Real,
            nodes: vec![ProjectedEdit {
                id: "middle".into(),
                time_seconds: 3.0,
                physical_value: path(&original).nodes[1].c[0],
            }],
        },
    )
    .unwrap();
    assert_eq!(path(&moved).nodes[1].jets, Some(free_jets()));
    assert_eq!(path(&moved).nodes[1].time, 3.0);
    assert!(moved
        .map_path()
        .unwrap()
        .diagnostics()
        .iter()
        .all(|d| !d.reused));
    let fresh = CompiledProject::compile(moved.project().clone()).unwrap();
    for time in [0.3, 1.7, 3.0, 4.2, 5.8] {
        assert_eq!(
            moved.authored_c(time).unwrap(),
            fresh.authored_c(time).unwrap()
        );
    }
    assert_cartesian_join(&moved, 3.0, free_jets());
}

#[test]
fn inserting_a_shared_node_samples_its_nonzero_jet_in_the_persisted_clock() {
    let original = CompiledProject::compile(project_with_shared_node()).unwrap();
    let score = edit(
        &original,
        &MapEdit::Convert {
            axis: MapComponent::Real,
            id_prefix: "score".into(),
            clock: Some(AutomationClock::ScoreQuarterNotes),
        },
    )
    .unwrap();
    for compiled in [&original, &score] {
        let time_seconds = 1.2;
        let time = compiled
            .transport()
            .clock_position(path(compiled).time_coordinate, time_seconds)
            .unwrap();
        let c = compiled.authored_c(time_seconds).unwrap();
        let jets = compiled.map_path().unwrap().covariant_jet(time).unwrap();
        assert!(!jets.is_zero());
        let inserted = edit(
            compiled,
            &MapEdit::Insert {
                axis: MapComponent::Imag,
                node_id: "inserted".into(),
                time_seconds,
                physical_value: None,
            },
        )
        .unwrap();
        let node = path(&inserted)
            .nodes
            .iter()
            .find(|node| node.id == "inserted")
            .unwrap();
        assert_eq!((node.time, node.c, node.jets), (time, c, Some(jets)));
        for node in &path(compiled).nodes {
            assert_eq!(
                path(&inserted).nodes.iter().find(|n| n.id == node.id),
                Some(node)
            );
        }
        let removed = edit(
            &inserted,
            &MapEdit::Delete {
                axis: MapComponent::Real,
                node_ids: vec!["inserted".into()],
            },
        )
        .unwrap();
        assert_eq!(removed.project(), compiled.project());
        for t in [0.4, 1.2, 2.7, 5.3] {
            assert_eq!(
                removed.authored_c(t).unwrap(),
                compiled.authored_c(t).unwrap()
            );
        }
    }
}

#[test]
fn moving_a_map_point_transports_all_three_shared_vectors_at_fixed_time() {
    let original = CompiledProject::compile(project_with_shared_node()).unwrap();
    let saved = original.project().to_json().unwrap();
    let before = path(&original).nodes[1].clone();
    let c = [before.c[0] + 1e-5, before.c[1] - 2e-5];
    let action = MapEdit::MovePoint {
        axis: MapComponent::Real,
        node_id: before.id.clone(),
        c,
    };
    let moved = edit(&original, &action).unwrap();
    let again = edit(&original, &action).unwrap();
    let node = &path(&moved).nodes[1];
    assert_eq!((&node.id, node.time, node.c), (&before.id, before.time, c));
    assert_eq!(node, &path(&again).nodes[1]);
    assert_eq!(original.project().to_json().unwrap(), saved);
    // A loaded project must select the same local solution as this edit. The
    // saved document, rather than an unpersisted Newton warm start, owns it.
    let fresh = CompiledProject::compile(moved.project().clone()).unwrap();
    for time in [0.3, 1.7, 2.0, 4.2, 5.8] {
        assert_eq!(
            moved.authored_c(time).unwrap(),
            fresh.authored_c(time).unwrap()
        );
    }
    // Returning along the reverse short geodesic must restore every vector,
    // including advanced derivatives, to the numerical transport tolerance.
    let restored = edit(
        &moved,
        &MapEdit::MovePoint {
            axis: MapComponent::Imag,
            node_id: before.id.clone(),
            c: before.c,
        },
    )
    .unwrap();
    for derivative in [
        MapDerivative::Velocity,
        MapDerivative::Acceleration,
        MapDerivative::Jerk,
    ] {
        assert_ne!(
            vector(node.jets.unwrap(), derivative),
            vector(free_jets(), derivative)
        );
        near_vector(
            vector(path(&restored).nodes[1].jets.unwrap(), derivative),
            vector(free_jets(), derivative),
            1e-10,
        );
    }
    let real = project_nodes(moved.project(), moved.transport(), MapComponent::Real).unwrap();
    let imag = project_nodes(moved.project(), moved.transport(), MapComponent::Imag).unwrap();
    assert_eq!((real[1].c, real[1].jets), (imag[1].c, imag[1].jets));
}

#[test]
fn hard_tempo_changes_require_zero_shared_jets_and_rejected_edits_are_transactional() {
    let mut project = project_with_shared_node();
    project.instrument.c_path.as_mut().unwrap().time_coordinate =
        AutomationClock::ScoreQuarterNotes;
    project.transport.tempo_changes.push(TempoChange {
        quarter_notes: 2.0,
        quarter_notes_per_minute: 90.0,
    });
    assert!(CompiledProject::compile(project.clone())
        .unwrap_err()
        .contains("zero-jet"));
    project.instrument.c_path.as_mut().unwrap().nodes[1].jets = Some(MapJets::default());
    let compiled = CompiledProject::compile(project).unwrap();
    let original = compiled.project().to_json().unwrap();
    for derivative in [
        MapDerivative::Velocity,
        MapDerivative::Acceleration,
        MapDerivative::Jerk,
    ] {
        let failure = edit(
            &compiled,
            &MapEdit::Jet {
                axis: MapComponent::Real,
                node_id: "middle".into(),
                derivative,
                value: [1e-6, 0.0],
            },
        )
        .unwrap_err();
        assert!(failure.contains("zero-jet"), "{failure}");
    }
    let invalid = [
        MapEdit::Jet {
            axis: MapComponent::Real,
            node_id: "start".into(),
            derivative: MapDerivative::Velocity,
            value: [f64::INFINITY, 0.0],
        },
        MapEdit::Handle {
            axis: MapComponent::Real,
            node_id: "start".into(),
            derivative: MapDerivative::Velocity,
            side: HandleSide::Incoming,
            physical_value: Some(C[0]),
            c: None,
        },
        MapEdit::Handle {
            axis: MapComponent::Real,
            node_id: "middle".into(),
            derivative: MapDerivative::Velocity,
            side: HandleSide::Outgoing,
            physical_value: Some(C[0]),
            c: Some(C),
        },
        MapEdit::Handle {
            axis: MapComponent::Real,
            node_id: "middle".into(),
            derivative: MapDerivative::Velocity,
            side: HandleSide::Outgoing,
            physical_value: None,
            c: None,
        },
        MapEdit::MovePoint {
            axis: MapComponent::Imag,
            node_id: "middle".into(),
            c: [2.0, 0.0],
        },
    ];
    for action in invalid {
        assert!(edit(&compiled, &action).is_err());
        assert_eq!(compiled.project().to_json().unwrap(), original);
    }
}
