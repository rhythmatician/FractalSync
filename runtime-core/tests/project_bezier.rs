use runtime_core::choreography_routing::Bounds;
use runtime_core::project_bezier::{
    cubic_jet, parameter_to_clock, BezierCurve, BezierHandle, BezierNode, CompiledBezier, CubicTime,
};
use runtime_core::project_spline::SplineCoordinate;
use runtime_core::project_transport::AutomationClock;

fn handle(time: f64, value: f64) -> Option<BezierHandle> {
    Some(BezierHandle { time, value })
}

fn pair(times: [f64; 4], values: [f64; 4]) -> BezierCurve {
    BezierCurve {
        time_coordinate: AutomationClock::SongSeconds,
        coordinate: SplineCoordinate::Linear,
        nodes: vec![
            BezierNode {
                id: "a".into(),
                time: times[0],
                value: values[0],
                incoming: None,
                outgoing: handle(times[1], values[1]),
            },
            BezierNode {
                id: "b".into(),
                time: times[3],
                value: values[3],
                incoming: handle(times[2], values[2]),
                outgoing: None,
            },
        ],
    }
}

fn broad() -> Bounds {
    Bounds {
        min: -100.0,
        max: 100.0,
    }
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.17e} != {expected:.17e}; error {:.3e}",
        (actual - expected).abs()
    );
}

fn bernstein(points: [f64; 4], u: f64) -> f64 {
    let v = 1.0 - u;
    v * v * v * points[0]
        + 3.0 * v * v * u * points[1]
        + 3.0 * v * u * u * points[2]
        + u * u * u * points[3]
}

#[test]
fn one_segment_is_the_actual_parametric_cubic_even_with_nonuniform_time_controls() {
    let times = [0.0, 0.4, 2.3, 3.0];
    let values = [0.1, 0.8, -0.2, 1.0];
    let compiled = CompiledBezier::compile(&pair(times, values), &broad(), 3.0).unwrap();
    for index in 0..=100 {
        let u = index as f64 / 100.0;
        let time = bernstein(times, u);
        near(
            compiled.evaluate(time).unwrap(),
            bernstein(values, u),
            5e-13,
        );
    }
    // Independent endpoint formulas, including a nonlinear time cubic.
    let t1 = 3.0 * (times[1] - times[0]);
    let t2 = 6.0 * (times[2] - 2.0 * times[1] + times[0]);
    let q1 = 3.0 * (values[1] - values[0]);
    let q2 = 6.0 * (values[2] - 2.0 * values[1] + values[0]);
    let jet = compiled.coordinate_jet(0.0).unwrap();
    near(jet[1], q1 / t1, 1e-13);
    near(jet[2], (q2 * t1 - q1 * t2) / t1.powi(3), 1e-12);
}

#[test]
fn changing_handle_reach_at_fixed_slope_changes_curvature_and_the_curve() {
    let original = pair([0.0, 0.2, 0.8, 1.0], [0.0, 0.1, 1.1, 1.0]);
    let mut longer = original.clone();
    longer.nodes[0].outgoing = handle(0.4, 0.2);
    let a = CompiledBezier::compile(&original, &broad(), 1.0).unwrap();
    let b = CompiledBezier::compile(&longer, &broad(), 1.0).unwrap();
    near(a.coordinate_jet(0.0).unwrap()[1], 0.5, 1e-14);
    near(b.coordinate_jet(0.0).unwrap()[1], 0.5, 1e-14);
    assert!((a.coordinate_jet(0.0).unwrap()[2] - b.coordinate_jet(0.0).unwrap()[2]).abs() > 1.0);
    assert!((a.evaluate(0.4).unwrap() - b.evaluate(0.4).unwrap()).abs() > 0.03);
    assert_eq!(original.nodes[0].value, longer.nodes[0].value);
}

#[test]
fn neighboring_control_point_contributes_to_acceleration() {
    let original = pair([0.0, 0.25, 0.75, 1.0], [0.0, 0.25, 1.0, 1.0]);
    let mut changed = original.clone();
    changed.nodes[1].incoming.as_mut().unwrap().value = 0.7;
    let a = CompiledBezier::compile(&original, &broad(), 1.0).unwrap();
    let b = CompiledBezier::compile(&changed, &broad(), 1.0).unwrap();
    assert_eq!(
        a.coordinate_jet(0.0).unwrap()[1],
        b.coordinate_jet(0.0).unwrap()[1]
    );
    assert!((a.coordinate_jet(0.0).unwrap()[2] - b.coordinate_jet(0.0).unwrap()[2]).abs() > 1.0);
}

fn joined() -> BezierCurve {
    BezierCurve {
        time_coordinate: AutomationClock::SongSeconds,
        coordinate: SplineCoordinate::Linear,
        nodes: vec![
            BezierNode {
                id: "a".into(),
                time: 0.0,
                value: 0.0,
                incoming: None,
                outgoing: handle(0.2, 0.1),
            },
            BezierNode {
                id: "b".into(),
                time: 1.0,
                value: 0.7,
                incoming: handle(0.8, 0.6),
                outgoing: handle(1.5, 0.95),
            },
            BezierNode {
                id: "c".into(),
                time: 4.0,
                value: 1.0,
                incoming: handle(3.5, 1.3),
                outgoing: None,
            },
        ],
    }
}

#[test]
fn uneven_segments_share_c3_jets_without_persisting_user_derivatives() {
    let curve = joined();
    let compiled = CompiledBezier::compile(&curve, &broad(), 4.0).unwrap();
    let reference_left = parameter_to_clock(
        cubic_jet([0.0, 0.1, 0.6, 0.7], 1.0),
        CubicTime::new([0.0, 0.2, 0.8, 1.0]).unwrap().jet(1.0),
    )
    .unwrap();
    let reference_right = parameter_to_clock(
        cubic_jet([0.7, 0.95, 1.3, 1.0], 0.0),
        CubicTime::new([1.0, 1.5, 3.5, 4.0]).unwrap().jet(0.0),
    )
    .unwrap();
    let expected = compiled.coordinate_jet(1.0).unwrap();
    near(expected[1], 0.5, 1e-14);
    for order in 2..=3 {
        near(
            expected[order],
            0.75 * reference_left[order] + 0.25 * reference_right[order],
            1e-12,
        );
    }
    for sign in [-1.0, 1.0] {
        let coarse = compiled.coordinate_jet(1.0 + sign * 1e-5).unwrap();
        let fine = compiled.coordinate_jet(1.0 + sign * 1e-6).unwrap();
        for order in 0..=3 {
            let coarse_error = (coarse[order] - expected[order]).abs();
            let fine_error = (fine[order] - expected[order]).abs();
            assert!(
                fine_error < 0.11 * coarse_error + 1e-10,
                "order {order}, side {sign}: {coarse_error:e} -> {fine_error:e}"
            );
        }
    }
    let saved = serde_json::to_string(&curve).unwrap();
    for field in ["velocity", "acceleration", "jerk", "coefficients"] {
        assert!(!saved.contains(field));
    }
    let restored: BezierCurve = serde_json::from_str(&saved).unwrap();
    assert_eq!(restored, curve);
    let reopened = CompiledBezier::compile(&restored, &broad(), 4.0).unwrap();
    for i in 0..=80 {
        assert_eq!(
            compiled.coordinate_jet(i as f64 / 20.0).unwrap(),
            reopened.coordinate_jet(i as f64 / 20.0).unwrap()
        );
    }
}

#[test]
fn logarithmic_zoom_has_geometric_interpolation_and_positive_output() {
    let log = 16.0_f64.ln();
    let mut curve = pair([0.0, 0.2, 0.8, 1.0], [0.0, log * 0.2, log * 0.8, log]);
    curve.coordinate = SplineCoordinate::NaturalLog;
    let compiled = CompiledBezier::compile(
        &curve,
        &Bounds {
            min: 1.0,
            max: 17.0,
        },
        1.0,
    )
    .unwrap();
    near(compiled.evaluate(0.5).unwrap(), 4.0, 1e-12);
    for i in 0..=100 {
        let value = compiled.evaluate(i as f64 / 100.0).unwrap();
        assert!(value > 0.0);
    }
    assert!(CompiledBezier::compile(
        &curve,
        &Bounds {
            min: 0.0,
            max: 17.0
        },
        1.0
    )
    .is_err());
}

#[test]
fn angular_coordinates_remain_unwrapped() {
    let end = 4.0 * std::f64::consts::PI;
    let mut curve = pair(
        [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
        [0.0, end / 3.0, 2.0 * end / 3.0, end],
    );
    curve.coordinate = SplineCoordinate::UnwrappedRadians;
    let compiled = CompiledBezier::compile(&curve, &broad(), 1.0).unwrap();
    near(
        compiled.evaluate(0.75).unwrap(),
        3.0 * std::f64::consts::PI,
        1e-12,
    );
}

#[test]
fn time_controls_are_monotone_and_unaligned_joins_are_rejected() {
    for times in [
        [0.0, 0.8, 0.2, 1.0],
        [0.0, 0.0, 0.8, 1.0],
        [0.0, 0.2, 1.0, 1.0],
    ] {
        assert!(CubicTime::new(times).is_err());
    }
    let time = CubicTime::new([0.0, 0.5, 0.5, 1.0]).unwrap();
    for i in 0..=100 {
        let u = i as f64 / 100.0;
        assert!(time.jet(u)[1] > 0.0);
        near(time.parameter(time.jet(u)[0]).unwrap(), u, 2e-14);
    }
    let mut curve = joined();
    curve.nodes[1].outgoing.as_mut().unwrap().value += 0.1;
    assert!(CompiledBezier::compile(&curve, &broad(), 4.0)
        .unwrap_err()
        .contains("aligned"));
}

#[test]
fn bounds_cover_the_entire_curve_without_restricting_control_points_to_the_range() {
    let bounds = Bounds {
        min: -1.0,
        max: 1.0,
    };
    let safe = pair([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], [0.0, 1.1, 1.1, 0.0]);
    let compiled = CompiledBezier::compile(&safe, &bounds, 1.0).unwrap();
    near(compiled.evaluate(0.5).unwrap(), 0.825, 1e-12);
    let unsafe_curve = pair([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], [0.0, 3.0, 3.0, 0.0]);
    assert!(CompiledBezier::compile(&unsafe_curve, &bounds, 1.0).is_err());
}

#[test]
fn finite_tails_match_the_outer_jets_and_single_nodes_hold() {
    let curve = pair(
        [1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0],
        [1.0, 4.0 / 3.0, 5.0 / 3.0, 2.0],
    );
    let compiled = CompiledBezier::compile(
        &curve,
        &Bounds {
            min: -1.0,
            max: 4.0,
        },
        3.0,
    )
    .unwrap();
    for i in 0..=60 {
        let t = i as f64 / 20.0;
        near(compiled.evaluate(t).unwrap(), t, 1e-12);
    }
    assert!(!compiled.has_explicit_zero_jet(1.0));
    let held = BezierCurve {
        time_coordinate: AutomationClock::SongSeconds,
        coordinate: SplineCoordinate::Linear,
        nodes: vec![BezierNode {
            id: "held".into(),
            time: 1.0,
            value: 0.5,
            incoming: None,
            outgoing: None,
        }],
    };
    let held = CompiledBezier::compile(&held, &Bounds { min: 0.0, max: 1.0 }, 3.0).unwrap();
    for t in [0.0, 0.7, 1.0, 2.0, 3.0] {
        assert_eq!(held.coordinate_jet(t).unwrap(), [0.5, 0.0, 0.0, 0.0]);
        assert!(held.has_explicit_zero_jet(t));
    }
}

#[test]
fn shape_validation_rejects_ignored_controls_and_duplicate_ids() {
    let mut curve = pair([0.0, 0.2, 0.8, 1.0], [0.0, 0.1, 0.9, 1.0]);
    curve.nodes[0].incoming = handle(-0.2, -0.1);
    assert!(curve.validate_shape(&broad()).is_err());
    curve.nodes[0].incoming = None;
    curve.nodes[1].id = curve.nodes[0].id.clone();
    assert!(curve.validate_shape(&broad()).is_err());
}
