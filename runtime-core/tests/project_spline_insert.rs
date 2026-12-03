use runtime_core::choreography_routing::{Authored, Bounds};
use runtime_core::project::CompiledAuthored;
use runtime_core::project_authoring::{insert_node, project_nodes};
use runtime_core::project_spline::{
    CompiledSpline, EndpointContinuation, JetNode, Spline, SplineCoordinate,
};
use runtime_core::project_transport::{AutomationClock, CompiledTransport, ProjectTransport};

fn transport() -> CompiledTransport {
    CompiledTransport::compile(&ProjectTransport::default()).unwrap()
}

fn node(id: &str, time: f64, jet: [f64; 4]) -> JetNode {
    JetNode {
        id: id.into(),
        time,
        value: jet[0],
        velocity: jet[1],
        acceleration: jet[2],
        jerk: jet[3],
    }
}

fn fixture(coordinate: SplineCoordinate) -> Authored {
    Authored::Spline {
        spline: Spline {
            time_coordinate: AutomationClock::SongSeconds,
            coordinate,
            continuation: EndpointContinuation::Taylor,
            nodes: vec![
                node("original-a", 0.0, [-0.5, 0.2, 0.03, -0.004]),
                node("original-b", 4.0, [0.7, -0.05, 0.01, 0.003]),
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
        (actual - expected).abs() < 2e-10 * expected.abs().max(1.0),
        "{actual:.17} != {expected:.17}"
    );
}

fn same_curve(before: &Authored, after: &Authored, bounds: &Bounds, transport: &CompiledTransport) {
    let clock = spline(before).time_coordinate;
    let duration = transport.clock_position(clock, 4.0).unwrap();
    let original = CompiledSpline::compile(spline(before), bounds, duration).unwrap();
    let edited = CompiledSpline::compile(spline(after), bounds, duration).unwrap();
    let original_physical = CompiledAuthored::compile(before, bounds, 4.0, transport).unwrap();
    let edited_physical = CompiledAuthored::compile(after, bounds, 4.0, transport).unwrap();
    for sample in 0..=600 {
        let seconds = 4.0 * sample as f64 / 600.0;
        let position = transport.clock_position(clock, seconds).unwrap();
        let original_jet = original.coordinate_jet(position).unwrap();
        let edited_jet = edited.coordinate_jet(position).unwrap();
        for order in 0..4 {
            near(edited_jet[order], original_jet[order]);
        }
        near(
            edited_physical.evaluate(seconds).unwrap(),
            original_physical.evaluate(seconds).unwrap(),
        );
    }
    let original_nodes = project_nodes(before, transport).unwrap();
    let edited_nodes = project_nodes(after, transport).unwrap();
    for original_node in original_nodes {
        assert_eq!(
            edited_nodes.iter().find(|node| node.id == original_node.id),
            Some(&original_node)
        );
    }
}

#[test]
fn inserting_a_sample_splits_signed_and_log_curves_without_changing_jets_or_ids() {
    let transport = transport();
    for (coordinate, bounds) in [
        (
            SplineCoordinate::Linear,
            Bounds {
                min: -2.0,
                max: 2.0,
            },
        ),
        (
            SplineCoordinate::NaturalLog,
            Bounds {
                min: 0.05,
                max: 64.0,
            },
        ),
    ] {
        let before = fixture(coordinate);
        let after = insert_node(&before, &bounds, 4.0, &transport, "inserted", 1.37, None).unwrap();
        let nodes = &spline(&after).nodes;
        assert_eq!(
            nodes
                .iter()
                .map(|node| node.id.as_str())
                .collect::<Vec<_>>(),
            ["original-a", "inserted", "original-b"]
        );
        assert_eq!(nodes[0], spline(&before).nodes[0]);
        assert_eq!(nodes[2], spline(&before).nodes[1]);
        let original = CompiledSpline::compile(spline(&before), &bounds, 4.0).unwrap();
        let expected = original.coordinate_jet(1.37).unwrap();
        for (actual, expected) in nodes[1].jet().into_iter().zip(expected) {
            near(actual, expected);
        }
        assert_ne!(
            nodes[1].velocity, 0.0,
            "sample insertion must retain through-motion"
        );
        same_curve(&before, &after, &bounds, &transport);
    }
}

#[test]
fn score_clock_insertions_into_both_taylor_extensions_preserve_the_curve() {
    let transport = transport();
    let bounds = Bounds { min: 0.0, max: 2.0 };
    let before = Authored::Spline {
        spline: Spline {
            time_coordinate: AutomationClock::ScoreQuarterNotes,
            coordinate: SplineCoordinate::Linear,
            continuation: EndpointContinuation::Taylor,
            nodes: vec![
                node("a", 2.0, [0.5, 0.1, 0.02, -0.002]),
                node("b", 6.0, [0.8, 0.05, -0.01, 0.001]),
            ],
        },
    };
    let after_left = insert_node(&before, &bounds, 4.0, &transport, "before", 0.375, None).unwrap();
    let after = insert_node(&after_left, &bounds, 4.0, &transport, "after", 3.625, None).unwrap();
    assert_eq!(spline(&after).nodes[0].time, 0.75);
    assert_eq!(spline(&after).nodes[3].time, 7.25);
    assert_eq!(
        spline(&after).time_coordinate,
        AutomationClock::ScoreQuarterNotes
    );
    same_curve(&before, &after, &bounds, &transport);
}

#[test]
fn explicit_clicked_value_inserts_a_zero_jet_in_the_saved_coordinate() {
    let transport = transport();
    let bounds = Bounds {
        min: 0.05,
        max: 64.0,
    };
    let before = fixture(SplineCoordinate::NaturalLog);
    let after = insert_node(&before, &bounds, 4.0, &transport, "clicked", 1.0, Some(3.0)).unwrap();
    let clicked = spline(&after)
        .nodes
        .iter()
        .find(|node| node.id == "clicked")
        .unwrap();
    near(clicked.value, 3.0_f64.ln());
    assert!(clicked.has_zero_derivatives());
    let compiled = CompiledAuthored::compile(&after, &bounds, 4.0, &transport).unwrap();
    near(compiled.evaluate(1.0).unwrap(), 3.0);
    assert_eq!(spline(&after).nodes[0], spline(&before).nodes[0]);
    assert_eq!(spline(&after).nodes[2], spline(&before).nodes[1]);
}

#[test]
fn invalid_insertions_are_rejected_without_returning_a_different_representation() {
    let transport = transport();
    let bounds = Bounds {
        min: -2.0,
        max: 2.0,
    };
    let before = fixture(SplineCoordinate::Linear);
    for (id, time, value) in [
        ("", 1.0, None),
        ("original-a", 1.0, None),
        ("duplicate-time", 0.0, None),
        ("negative", -0.1, None),
        ("beyond", 4.1, None),
        ("nan", f64::NAN, None),
        ("outside", 1.0, Some(3.0)),
        ("infinite", 1.0, Some(f64::INFINITY)),
    ] {
        assert!(
            insert_node(&before, &bounds, 4.0, &transport, id, time, value).is_err(),
            "accepted {id}"
        );
    }
    assert!(insert_node(
        &Authored::Constant { value: 0.5 },
        &bounds,
        4.0,
        &transport,
        "new",
        1.0,
        None
    )
    .is_err());
    let mut malformed = before.clone();
    if let Authored::Spline { spline } = &mut malformed {
        spline.nodes[0].jerk = f64::NAN;
    }
    assert!(insert_node(&malformed, &bounds, 4.0, &transport, "new", 1.0, None).is_err());
    let logarithmic = fixture(SplineCoordinate::NaturalLog);
    assert!(insert_node(
        &logarithmic,
        &Bounds {
            min: 0.05,
            max: 64.0
        },
        4.0,
        &transport,
        "zero",
        1.0,
        Some(0.0)
    )
    .is_err());
}
