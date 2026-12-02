use runtime_core::choreography_routing::Bounds;
use runtime_core::project_spline::{
    CompiledSpline, EndpointContinuation, JetNode, Spline, SplineCoordinate,
};
use runtime_core::project_transport::AutomationClock;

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

fn curve(nodes: Vec<JetNode>) -> Spline {
    Spline {
        time_coordinate: AutomationClock::SongSeconds,
        coordinate: SplineCoordinate::Linear,
        continuation: EndpointContinuation::Taylor,
        nodes,
    }
}

fn polynomial_jet(coefficients: &[f64], time: f64) -> [f64; 4] {
    let mut derivative = coefficients.to_vec();
    std::array::from_fn(|_| {
        let value = derivative
            .iter()
            .rev()
            .fold(0.0, |value, coefficient| value * time + coefficient);
        derivative = derivative
            .iter()
            .enumerate()
            .skip(1)
            .map(|(power, coefficient)| power as f64 * coefficient)
            .collect();
        value
    })
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{actual:.17} != {expected:.17}"
    );
}

#[test]
fn stable_jet_retains_small_derivatives_near_both_ends_of_an_absolute_position_span() {
    let width = 0.001_f64;
    let left = [-0.745, 0.00003, 0.000004, -0.0000002];
    let right = [
        left[0] + left[1] * width + left[2] * width.powi(2) / 2.0 + left[3] * width.powi(3) / 6.0,
        left[1] + left[2] * width + left[3] * width.powi(2) / 2.0,
        left[2] + left[3] * width,
        left[3],
    ];
    let compiled = CompiledSpline::compile(
        &curve(vec![node("left", 0.0, left), node("right", width, right)]),
        &Bounds {
            min: -1.0,
            max: 1.0,
        },
        width,
    )
    .unwrap();
    for (time, expected) in [(1e-12, left), (width - 1e-12, right)] {
        let actual = compiled.coordinate_jet_stable(time).unwrap();
        for order in 1..4 {
            assert!(
                (actual[order] - expected[order]).abs() < 1e-10,
                "order {order}: {actual:?} vs {expected:?}"
            );
        }
    }
    for time in [0.0, width * 0.25, width * 0.5, width * 0.75, width] {
        let stable = compiled.coordinate_jet_stable(time).unwrap();
        assert!((stable[0] - compiled.evaluate(time).unwrap()).abs() < 3e-16);
    }
}

#[test]
fn reconstructs_a_degree_seven_polynomial_and_all_three_derivatives() {
    let coefficients = [0.5, -0.2, 0.1, 0.03, -0.004, 0.0007, -0.0001, 0.00001];
    let spline = curve(vec![
        node("a", 0.5, polynomial_jet(&coefficients, 0.5)),
        node("b", 2.5, polynomial_jet(&coefficients, 2.5)),
    ]);
    let compiled = CompiledSpline::compile(
        &spline,
        &Bounds {
            min: -10.0,
            max: 10.0,
        },
        3.0,
    )
    .unwrap();
    for sample in 0..=100 {
        let time = 0.5 + 2.0 * sample as f64 / 100.0;
        let actual = compiled.coordinate_jet(time).unwrap();
        let expected = polynomial_jet(&coefficients, time);
        for order in 0..4 {
            close(actual[order], expected[order], 2e-12);
        }
        close(compiled.evaluate(time).unwrap(), expected[0], 2e-12);
    }
}

#[test]
fn a_shared_nonzero_interior_jet_is_cubically_continuous() {
    let interior = [0.4, 0.1, 0.02, 0.01];
    let mut spline = curve(vec![
        node("start", 0.0, [0.1, 0.0, 0.0, 0.0]),
        node("through", 1.0, interior),
        node("end", 3.0, [0.8, 0.0, 0.0, 0.0]),
    ]);
    spline.continuation = EndpointContinuation::Hold;
    let compiled = CompiledSpline::compile(&spline, &Bounds { min: 0.0, max: 1.0 }, 4.0).unwrap();
    assert_eq!(compiled.coordinate_jet(1.0).unwrap(), interior);
    for time in [1.0 - 1e-7, 1.0 + 1e-7] {
        let nearby = compiled.coordinate_jet(time).unwrap();
        for order in 0..4 {
            close(nearby[order], interior[order], 1e-4);
        }
    }
    assert!(!compiled.has_explicit_zero_jet(1.0));
    assert!(compiled.has_explicit_zero_jet(0.0));
    assert!(compiled.has_explicit_zero_jet(3.0));
    assert!(compiled.has_explicit_zero_jet(3.5));
    assert_eq!(compiled.coordinate_jet(3.5).unwrap(), [0.8, 0.0, 0.0, 0.0]);
}

#[test]
fn taylor_continuation_preserves_all_endpoint_derivatives() {
    let coefficients = [0.4, 0.02, -0.003, 0.0004];
    let spline = curve(vec![node("only", 1.5, polynomial_jet(&coefficients, 1.5))]);
    let compiled = CompiledSpline::compile(&spline, &Bounds { min: 0.0, max: 1.0 }, 4.0).unwrap();
    for time in [0.0, 0.5, 1.5 - 1e-7, 1.5, 1.5 + 1e-7, 3.0, 4.0] {
        let actual = compiled.coordinate_jet(time).unwrap();
        let expected = polynomial_jet(&coefficients, time);
        for order in 0..4 {
            close(actual[order], expected[order], 2e-13);
        }
    }
    assert!(!compiled.has_explicit_zero_jet(0.5));
    assert!(compiled.evaluate(-f64::EPSILON).is_err());
    assert!(compiled.evaluate(4.0 + 1e-6).is_err());
    assert!(compiled.evaluate(f64::NAN).is_err());
}

#[test]
fn hold_rejects_nonzero_outer_jets_instead_of_hiding_a_discontinuity() {
    for order in 1..4 {
        let mut jet = [0.5, 0.0, 0.0, 0.0];
        jet[order] = 0.01;
        let mut spline = curve(vec![node("a", 0.0, jet), node("b", 1.0, jet)]);
        spline.continuation = EndpointContinuation::Hold;
        assert!(
            CompiledSpline::compile(&spline, &Bounds { min: 0.0, max: 1.0 }, 1.0)
                .unwrap_err()
                .contains("hold continuation")
        );
    }
}

#[test]
fn taylor_extensions_are_included_in_bounds_validation() {
    let spline = curve(vec![node("a", 0.0, [0.5, 1.0, 0.0, 0.0])]);
    let bounds = Bounds { min: 0.0, max: 1.0 };
    spline.validate_shape(&bounds).unwrap();
    let short = CompiledSpline::compile(&spline, &bounds, 0.1).unwrap();
    close(short.evaluate(0.1).unwrap(), 0.6, 1e-15);
    assert!(CompiledSpline::compile(&spline, &bounds, 1.0).is_err());
}

#[test]
fn logarithmic_values_and_jets_are_not_legacy_physical_interpolation() {
    let mut spline = curve(vec![
        node("a", 0.0, [0.0, 0.0, 0.0, 0.0]),
        node("b", 2.0, [9.0_f64.ln(), 0.0, 0.0, 0.0]),
    ]);
    spline.coordinate = SplineCoordinate::NaturalLog;
    spline.continuation = EndpointContinuation::Hold;
    let bounds = Bounds {
        min: 0.05,
        max: 64.0,
    };
    let compiled = CompiledSpline::compile(&spline, &bounds, 3.0).unwrap();
    close(compiled.evaluate(1.0).unwrap(), 3.0, 1e-14);
    close(
        compiled.coordinate_jet(1.0).unwrap()[0],
        3.0_f64.ln(),
        1e-14,
    );
    assert!((compiled.evaluate(1.0).unwrap() - 5.0).abs() > 1.0);
    assert!(CompiledSpline::compile(
        &spline,
        &Bounds {
            min: 0.0,
            max: 64.0
        },
        3.0
    )
    .is_err());
}

#[test]
fn unwrapped_angular_curves_do_not_jump_at_pi() {
    let mut spline = curve(vec![
        node("a", 0.0, [3.0, 1.0, 0.0, 0.0]),
        node("b", 1.0, [4.0, 1.0, 0.0, 0.0]),
    ]);
    spline.coordinate = SplineCoordinate::UnwrappedRadians;
    let compiled = CompiledSpline::compile(
        &spline,
        &Bounds {
            min: -10.0,
            max: 10.0,
        },
        1.0,
    )
    .unwrap();
    close(compiled.evaluate(0.5).unwrap(), 3.5, 1e-14);
    close(compiled.coordinate_jet(0.5).unwrap()[1], 1.0, 1e-14);
}

#[test]
fn full_segment_certificate_rejects_overshoot_between_valid_nodes() {
    let spline = curve(vec![
        node("a", 0.0, [0.5, 10.0, 0.0, 0.0]),
        node("b", 1.0, [0.5, -10.0, 0.0, 0.0]),
    ]);
    assert!(CompiledSpline::compile(&spline, &Bounds { min: 0.0, max: 1.0 }, 1.0).is_err());
}

#[test]
fn certificate_detects_an_extremum_that_a_coarse_sample_grid_misses() {
    let apex = 0.123456789;
    let polynomial = [1.0 + 1e-10 - apex * apex, 2.0 * apex, -1.0];
    assert!(polynomial_jet(&polynomial, apex)[0] > 1.0);
    for sample in 0..=1000 {
        assert!(polynomial_jet(&polynomial, sample as f64 / 1000.0)[0] < 1.0);
    }
    let spline = curve(vec![
        node("a", 0.0, polynomial_jet(&polynomial, 0.0)),
        node("b", 1.0, polynomial_jet(&polynomial, 1.0)),
    ]);
    assert!(CompiledSpline::compile(&spline, &Bounds { min: 0.0, max: 1.0 }, 1.0).is_err());
}

#[test]
fn subdivision_certifies_a_safe_curve_whose_initial_control_hull_exceeds_bounds() {
    // p(t)=3.6t(1-t), max 0.9. Its elevated degree-seven Bernstein controls
    // include 36/35 > 1, so checking only the original control hull rejects it.
    let spline = curve(vec![
        node("a", 0.0, [0.0, 3.6, -7.2, 0.0]),
        node("b", 1.0, [0.0, -3.6, -7.2, 0.0]),
    ]);
    let compiled = CompiledSpline::compile(&spline, &Bounds { min: 0.0, max: 1.0 }, 1.0).unwrap();
    close(compiled.evaluate(0.5).unwrap(), 0.9, 2e-14);
}

#[test]
fn an_inconclusive_bound_certificate_is_explicitly_rejected() {
    // The true maximum touches 1. Interval roundoff prevents this particular
    // representation from proving <=1 at the extremum; acceptance must fail.
    let spline = curve(vec![
        node("a", 0.0, [0.0, 4.0, -8.0, 0.0]),
        node("b", 1.0, [0.0, -4.0, -8.0, 0.0]),
    ]);
    let error = CompiledSpline::compile(&spline, &Bounds { min: 0.0, max: 1.0 }, 1.0).unwrap_err();
    assert!(error.contains("cannot certify"), "{error}");
}

#[test]
fn zero_jet_curves_can_touch_bounds_and_have_structural_holds() {
    let mut spline = curve(vec![
        node("a", 1.0, [0.0, 0.0, 0.0, 0.0]),
        node("b", 2.0, [1.0, 0.0, 0.0, 0.0]),
        node("c", 3.0, [1.0, 0.0, 0.0, 0.0]),
    ]);
    spline.continuation = EndpointContinuation::Hold;
    let compiled = CompiledSpline::compile(&spline, &Bounds { min: 0.0, max: 1.0 }, 4.0).unwrap();
    for time in [0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0] {
        assert!(compiled.has_explicit_zero_jet(time));
        assert!(compiled.evaluate(time).is_ok());
    }
    assert!(!compiled.has_explicit_zero_jet(1.5));
    assert!(!compiled.has_explicit_zero_jet(5.0));
}

#[test]
fn rejects_invalid_times_ids_nonfinite_data_and_overflow() {
    let bounds = Bounds { min: 0.0, max: 1.0 };
    let valid = curve(vec![
        node("a", 0.0, [0.2, 0.0, 0.0, 0.0]),
        node("b", 1.0, [0.8, 0.0, 0.0, 0.0]),
    ]);
    let mut variants = vec![];
    let mut duplicate = valid.clone();
    duplicate.nodes[1].id = "a".into();
    variants.push(duplicate);
    let mut reversed = valid.clone();
    reversed.nodes.reverse();
    variants.push(reversed);
    let mut equal = valid.clone();
    equal.nodes[1].time = 0.0;
    variants.push(equal);
    let mut negative = valid.clone();
    negative.nodes[0].time = -1.0;
    variants.push(negative);
    let mut outside = valid.clone();
    outside.nodes[1].time = 3.0;
    variants.push(outside);
    let mut nonfinite_time = valid.clone();
    nonfinite_time.nodes[1].time = f64::NAN;
    variants.push(nonfinite_time);
    let mut nonfinite_jet = valid.clone();
    nonfinite_jet.nodes[1].jerk = f64::INFINITY;
    variants.push(nonfinite_jet);
    let mut overflow = valid.clone();
    overflow.nodes[1].velocity = f64::MAX;
    variants.push(overflow);
    let mut empty = valid.clone();
    empty.nodes.clear();
    variants.push(empty);
    for spline in variants {
        assert!(CompiledSpline::compile(&spline, &bounds, 2.0).is_err());
    }
    for duration in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(CompiledSpline::compile(&valid, &bounds, duration).is_err());
    }
}

#[test]
fn serde_preserves_clock_coordinate_all_jets_and_rejects_ambiguous_fields() {
    let mut spline = curve(vec![
        node("a", 0.0, [0.1, 0.01, 0.001, 0.0001]),
        node("b", 4.0, [0.2, 0.01, 0.001, 0.0001]),
    ]);
    spline.time_coordinate = AutomationClock::ScoreQuarterNotes;
    spline.coordinate = SplineCoordinate::NaturalLog;
    let json = serde_json::to_string(&spline).unwrap();
    assert!(json.contains("score_quarter_notes"));
    assert_eq!(serde_json::from_str::<Spline>(&json).unwrap(), spline);
    let mut unknown = serde_json::to_value(&spline).unwrap();
    unknown["nodes"][0]["tension"] = serde_json::json!(0.5);
    assert!(serde_json::from_value::<Spline>(unknown).is_err());
    let mut ambiguous = serde_json::to_value(&spline).unwrap();
    ambiguous.as_object_mut().unwrap().remove("coordinate");
    assert!(serde_json::from_value::<Spline>(ambiguous).is_err());
}
