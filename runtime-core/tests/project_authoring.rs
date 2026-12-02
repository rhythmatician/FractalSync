use runtime_core::choreography_routing::{Authored, Bounds, Interpolation, Key};
use runtime_core::project_authoring::{
    edit_projected_nodes, project_nodes, to_spline, ProjectedNodeEdit,
};
use runtime_core::project_spline::{
    CompiledSpline, EndpointContinuation, JetNode, Spline, SplineCoordinate,
};
use runtime_core::project_transport::{
    AutomationClock, CompiledTransport, ProjectTransport, TempoChange,
};

fn transport() -> CompiledTransport {
    CompiledTransport::compile(&ProjectTransport::default()).unwrap()
}

fn bounds() -> Bounds {
    Bounds {
        min: 0.01,
        max: 10.0,
    }
}

fn source_spline() -> Authored {
    Authored::Spline {
        spline: Spline {
            time_coordinate: AutomationClock::SongSeconds,
            coordinate: SplineCoordinate::Linear,
            continuation: EndpointContinuation::Taylor,
            nodes: vec![
                JetNode {
                    id: "a".into(),
                    time: 0.0,
                    value: 2.0,
                    velocity: 0.2,
                    acceleration: 0.04,
                    jerk: 0.006,
                },
                JetNode {
                    id: "b".into(),
                    time: 4.0,
                    value: 3.0,
                    velocity: 0.1,
                    acceleration: -0.02,
                    jerk: 0.005,
                },
            ],
        },
    }
}

fn spline(authored: &Authored) -> &Spline {
    match authored {
        Authored::Spline { spline } => spline,
        _ => panic!("expected spline"),
    }
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * expected.abs().max(1.0),
        "expected {expected}, got {actual}"
    );
}

#[test]
fn empty_legacy_envelope_retains_its_fallback_when_enabling_derivatives() {
    let transport = transport();
    let old = Authored::Envelope {
        interpolation: Interpolation::Septic,
        keys: vec![],
        fallback: Some(1.5),
    };
    let converted = to_spline(
        &old,
        &bounds(),
        4.0,
        &transport,
        AutomationClock::ScoreQuarterNotes,
        SplineCoordinate::NaturalLog,
        EndpointContinuation::Hold,
        "fallback",
    )
    .unwrap();
    let curve = CompiledSpline::compile(spline(&converted), &bounds(), 8.0).unwrap();
    assert_eq!(spline(&converted).nodes.len(), 2);
    for time in [0.0, 0.125, 4.0, 8.0] {
        near(curve.evaluate(time).unwrap(), 1.5);
    }
}

#[test]
fn constant_and_legacy_septic_conversion_preserve_ids_values_and_zero_jets() {
    let transport = transport();
    let converted = to_spline(
        &Authored::Constant { value: 2.0 },
        &bounds(),
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::Linear,
        EndpointContinuation::Hold,
        "new",
    )
    .unwrap();
    let nodes = &spline(&converted).nodes;
    assert_eq!(
        (nodes[0].id.as_str(), nodes[1].id.as_str()),
        ("new.0", "new.1")
    );
    assert_eq!((nodes[0].time, nodes[1].time), (0.0, 4.0));
    assert!(nodes
        .iter()
        .all(|n| n.value == 2.0 && n.velocity == 0.0 && n.acceleration == 0.0 && n.jerk == 0.0));
    let legacy = Authored::Envelope {
        interpolation: Interpolation::Septic,
        keys: vec![
            Key {
                id: "old-a".into(),
                time: 0.0,
                value: 1.0,
            },
            Key {
                id: "old-b".into(),
                time: 4.0,
                value: 3.0,
            },
        ],
        fallback: None,
    };
    let converted = to_spline(
        &legacy,
        &bounds(),
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::Linear,
        EndpointContinuation::Hold,
        "unused",
    )
    .unwrap();
    let nodes = &spline(&converted).nodes;
    assert_eq!(
        (nodes[0].id.as_str(), nodes[1].id.as_str()),
        ("old-a", "old-b")
    );
    assert_eq!((nodes[0].value, nodes[1].value), (1.0, 3.0));
    let compiled = CompiledSpline::compile(spline(&converted), &bounds(), 4.0).unwrap();
    near(compiled.evaluate(2.0).unwrap(), 2.0);
}

#[test]
fn coordinate_conversion_applies_chain_rule_through_jerk_and_roundtrips_nodes() {
    let transport = transport();
    let original = source_spline();
    let logarithmic = to_spline(
        &original,
        &bounds(),
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::NaturalLog,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    let first = &spline(&logarithmic).nodes[0];
    near(first.value, 2.0_f64.ln());
    near(first.velocity, 0.1);
    near(first.acceleration, 0.01);
    near(first.jerk, -0.001);
    let restored = to_spline(
        &logarithmic,
        &bounds(),
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::Linear,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    for (actual, expected) in spline(&restored).nodes.iter().zip(&spline(&original).nodes) {
        assert_eq!(actual.id, expected.id);
        near(actual.time, expected.time);
        near(actual.value, expected.value);
        near(actual.velocity, expected.velocity);
        near(actual.acceleration, expected.acceleration);
        near(actual.jerk, expected.jerk);
    }
}

#[test]
fn clock_conversion_scales_derivatives_by_their_order() {
    let transport = transport();
    let original = source_spline();
    let score = to_spline(
        &original,
        &bounds(),
        4.0,
        &transport,
        AutomationClock::ScoreQuarterNotes,
        SplineCoordinate::Linear,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    let first = &spline(&score).nodes[0];
    assert_eq!(spline(&score).nodes[1].time, 8.0);
    near(first.velocity, 0.1);
    near(first.acceleration, 0.01);
    near(first.jerk, 0.00075);
    let restored = to_spline(
        &score,
        &bounds(),
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::Linear,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    assert_eq!(restored, original);
    let physical = CompiledSpline::compile(spline(&original), &bounds(), 4.0).unwrap();
    let score_compiled = CompiledSpline::compile(spline(&score), &bounds(), 8.0).unwrap();
    for step in 0..=100 {
        let seconds = f64::from(step) / 25.0;
        near(
            physical.evaluate(seconds).unwrap(),
            score_compiled.evaluate(seconds * 2.0).unwrap(),
        );
    }
}

#[test]
fn clock_conversion_preserves_spans_at_zero_jet_tempo_boundaries() {
    let mut map = ProjectTransport::default();
    map.tempo_changes.push(TempoChange {
        quarter_notes: 4.0,
        quarter_notes_per_minute: 60.0,
    });
    let transport = CompiledTransport::compile(&map).unwrap();
    let original = Authored::Spline {
        spline: Spline {
            time_coordinate: AutomationClock::SongSeconds,
            coordinate: SplineCoordinate::Linear,
            continuation: EndpointContinuation::Hold,
            nodes: [(0.0, 1.0), (2.0, 2.0), (4.0, 3.0)]
                .into_iter()
                .enumerate()
                .map(|(index, (time, value))| JetNode {
                    id: format!("n{index}"),
                    time,
                    value,
                    velocity: 0.0,
                    acceleration: 0.0,
                    jerk: 0.0,
                })
                .collect(),
        },
    };
    let converted = to_spline(
        &original,
        &bounds(),
        4.0,
        &transport,
        AutomationClock::ScoreQuarterNotes,
        SplineCoordinate::Linear,
        EndpointContinuation::Hold,
        "unused",
    )
    .unwrap();
    let compiled_before = CompiledSpline::compile(spline(&original), &bounds(), 4.0).unwrap();
    let compiled_after = CompiledSpline::compile(spline(&converted), &bounds(), 6.0).unwrap();
    assert_eq!(
        spline(&converted)
            .nodes
            .iter()
            .map(|node| node.time)
            .collect::<Vec<_>>(),
        [0.0, 4.0, 6.0]
    );
    for step in 0..=100 {
        let seconds = f64::from(step) / 25.0;
        near(
            compiled_before.evaluate(seconds).unwrap(),
            compiled_after
                .evaluate(transport.seconds_to_quarter_notes(seconds).unwrap())
                .unwrap(),
        );
    }
    let constant = to_spline(
        &Authored::Constant { value: 2.0 },
        &bounds(),
        4.0,
        &transport,
        AutomationClock::ScoreQuarterNotes,
        SplineCoordinate::Linear,
        EndpointContinuation::Hold,
        "constant",
    )
    .unwrap();
    assert_eq!(spline(&constant).nodes.len(), 2);
}

#[test]
fn conversion_rejects_unsafe_tempo_crossings_and_invalid_log_values() {
    let mut map = ProjectTransport::default();
    map.tempo_changes.push(TempoChange {
        quarter_notes: 4.0,
        quarter_notes_per_minute: 60.0,
    });
    let transport = CompiledTransport::compile(&map).unwrap();
    assert!(to_spline(
        &source_spline(),
        &bounds(),
        4.0,
        &transport,
        AutomationClock::ScoreQuarterNotes,
        SplineCoordinate::Linear,
        EndpointContinuation::Taylor,
        "unused"
    )
    .is_err());
    assert!(to_spline(
        &Authored::Constant { value: -1.0 },
        &Bounds {
            min: -2.0,
            max: -0.1
        },
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::NaturalLog,
        EndpointContinuation::Hold,
        "negative"
    )
    .is_err());
    assert!(to_spline(
        &Authored::Constant { value: 2.0 },
        &bounds(),
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::Linear,
        EndpointContinuation::Hold,
        ""
    )
    .is_err());
}

#[test]
fn projection_and_physical_edits_preserve_native_derivative_controls() {
    let transport = transport();
    let original = to_spline(
        &source_spline(),
        &bounds(),
        4.0,
        &transport,
        AutomationClock::ScoreQuarterNotes,
        SplineCoordinate::NaturalLog,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    let nodes = project_nodes(&original, &transport).unwrap();
    assert_eq!((nodes[1].time, nodes[1].time_seconds), (8.0, 4.0));
    near(nodes[1].physical_value, 3.0);
    let edited = edit_projected_nodes(
        &original,
        vec![ProjectedNodeEdit {
            id: "a".into(),
            time_seconds: 0.25,
            physical_value: 2.5,
        }],
        &transport,
    )
    .unwrap();
    let before = &spline(&original).nodes[0];
    let after = &spline(&edited).nodes[0];
    assert_eq!(after.time, 0.5);
    assert_eq!(after.value, 2.5_f64.ln());
    assert_eq!(
        (after.velocity, after.acceleration, after.jerk),
        (before.velocity, before.acceleration, before.jerk)
    );
    assert_eq!(spline(&edited).nodes[1], spline(&original).nodes[1]);
    assert_eq!(before.time, 0.0);
}

#[test]
fn projected_edits_reject_unknown_duplicate_nonfinite_or_nonpositive_log_values() {
    let transport = transport();
    let original = to_spline(
        &source_spline(),
        &bounds(),
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::NaturalLog,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    let valid = ProjectedNodeEdit {
        id: "a".into(),
        time_seconds: 1.0,
        physical_value: 2.0,
    };
    assert!(
        edit_projected_nodes(&original, vec![valid.clone(), valid.clone()], &transport).is_err()
    );
    let mut invalid = valid.clone();
    invalid.id = "missing".into();
    assert!(edit_projected_nodes(&original, vec![invalid], &transport).is_err());
    for value in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut invalid = valid.clone();
        invalid.physical_value = value;
        assert!(edit_projected_nodes(&original, vec![invalid], &transport).is_err());
    }
    for value in [-1.0, f64::INFINITY, f64::NAN] {
        let mut invalid = valid.clone();
        invalid.time_seconds = value;
        assert!(edit_projected_nodes(&original, vec![invalid], &transport).is_err());
    }
    assert_eq!(
        edit_projected_nodes(&original, vec![], &transport).unwrap(),
        original
    );
}

#[test]
fn unwrapped_coordinates_retain_full_turns_and_native_jets() {
    let transport = transport();
    let angle_bounds = Bounds {
        min: -100.0,
        max: 100.0,
    };
    let mut original = source_spline();
    if let Authored::Spline { spline } = &mut original {
        spline.nodes[0].value = 7.0;
        spline.nodes[1].value = 10.0;
    }
    let converted = to_spline(
        &original,
        &angle_bounds,
        4.0,
        &transport,
        AutomationClock::SongSeconds,
        SplineCoordinate::UnwrappedRadians,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    assert_eq!(spline(&converted).nodes, spline(&original).nodes);
    let projected = project_nodes(&converted, &transport).unwrap();
    assert_eq!(
        (projected[0].physical_value, projected[1].physical_value),
        (7.0, 10.0)
    );
}

#[test]
fn unchanged_projections_and_same_clock_conversion_preserve_saved_knots_exactly() {
    let mut map = ProjectTransport::default();
    map.tempo_changes[0].quarter_notes_per_minute = 97.3;
    let transport = CompiledTransport::compile(&map).unwrap();
    let mut original = to_spline(
        &source_spline(),
        &bounds(),
        4.0,
        &transport,
        AutomationClock::ScoreQuarterNotes,
        SplineCoordinate::NaturalLog,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    if let Authored::Spline { spline } = &mut original {
        spline.nodes[0].time = 0.123456789012345;
        spline.nodes[0].value = 0.712345678901234;
    }
    let projected = project_nodes(&original, &transport).unwrap();
    let unchanged = edit_projected_nodes(
        &original,
        projected
            .into_iter()
            .map(|node| ProjectedNodeEdit {
                id: node.id,
                time_seconds: node.time_seconds,
                physical_value: node.physical_value,
            })
            .collect(),
        &transport,
    )
    .unwrap();
    assert_eq!(unchanged, original);
    let unchanged = to_spline(
        &original,
        &bounds(),
        4.0,
        &transport,
        AutomationClock::ScoreQuarterNotes,
        SplineCoordinate::NaturalLog,
        EndpointContinuation::Taylor,
        "unused",
    )
    .unwrap();
    assert_eq!(unchanged, original);
}
