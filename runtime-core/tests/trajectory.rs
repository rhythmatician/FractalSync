use runtime_core::trajectory::{
    Jet, SepticSegment, TrajectoryExecutor, TrajectoryKnot, TrajectoryScore, TRAJECTORY_VERSION,
};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "actual={actual:?}, expected={expected:?}, tolerance={tolerance:?}"
    );
}

fn close_jet(actual: Jet, expected: Jet, tolerance: f64) {
    for (a, b) in [
        actual.position,
        actual.velocity,
        actual.acceleration,
        actual.jerk,
    ]
    .into_iter()
    .flatten()
    .zip(
        [
            expected.position,
            expected.velocity,
            expected.acceleration,
            expected.jerk,
        ]
        .into_iter()
        .flatten(),
    ) {
        close(a, b, tolerance);
    }
}

// Independent power-basis oracle, including every coefficient through degree 7.
fn polynomial(coefficients: &[[f64; 2]; 8], time: f64) -> Jet {
    let mut values = [[0.0; 2]; 4];
    for (order, output) in values.iter_mut().enumerate() {
        for degree in (order..8).rev() {
            let falling = ((degree - order + 1)..=degree).product::<usize>() as f64;
            for axis in 0..2 {
                output[axis] = output[axis] * time + coefficients[degree][axis] * falling;
            }
        }
    }
    Jet {
        position: values[0],
        velocity: values[1],
        acceleration: values[2],
        jerk: values[3],
    }
}

#[test]
fn arbitrary_septic_and_all_analytic_derivatives_are_reproduced() {
    let coefficients = [
        [-2.0, 0.7],
        [0.3, -0.4],
        [-0.2, 0.17],
        [0.1, -0.06],
        [-0.04, 0.05],
        [0.02, -0.01],
        [-0.003, 0.007],
        [0.001, -0.0007],
    ];
    let duration = 2.25;
    let segment = SepticSegment::new(
        polynomial(&coefficients, 0.0),
        polynomial(&coefficients, duration),
        duration,
    )
    .unwrap();
    for fraction in [0.0, 1e-9, 0.03, 0.2, 0.5, 0.8, 0.999999999, 1.0] {
        let time = duration * fraction;
        close_jet(
            segment.sample(time).unwrap(),
            polynomial(&coefficients, time),
            2e-11,
        );
    }
}

#[test]
fn time_scaling_preserves_endpoint_jets_and_scales_each_derivative() {
    let normalized_start = Jet {
        position: [-3.0, 0.25],
        velocity: [0.3, -0.1],
        acceleration: [0.2, 0.7],
        jerk: [-0.4, 0.6],
    };
    let normalized_end = Jet {
        position: [-1.7, -0.15],
        velocity: [-0.8, 0.2],
        acceleration: [0.1, -0.3],
        jerk: [0.6, -0.5],
    };
    let scale = |mut jet: Jet, duration: f64| {
        for axis in 0..2 {
            jet.velocity[axis] /= duration;
            jet.acceleration[axis] = jet.acceleration[axis] / duration / duration;
            jet.jerk[axis] = jet.jerk[axis] / duration / duration / duration;
        }
        jet
    };
    let normalized = SepticSegment::new(normalized_start, normalized_end, 1.0).unwrap();
    for duration in [0.001, 0.125, 7.0, 1_000.0] {
        let start = scale(normalized_start, duration);
        let end = scale(normalized_end, duration);
        let segment = SepticSegment::new(start, end, duration).unwrap();
        assert_eq!(segment.sample(0.0).unwrap(), start);
        assert_eq!(segment.sample(duration).unwrap(), end);
        close_jet(
            segment.sample(duration * 0.37).unwrap(),
            scale(normalized.sample(0.37).unwrap(), duration),
            2e-10,
        );
    }
}

#[test]
fn nonstationary_segment_endpoints_are_not_silently_clamped() {
    let start = Jet::at_rest([0.0, 0.0]);
    let end = Jet {
        position: [-10.0, 0.0],
        velocity: [0.5, -0.2],
        acceleration: [0.1, 0.2],
        jerk: [0.3, -0.1],
    };
    let segment = SepticSegment::new(start, end, 3.0).unwrap();
    assert_eq!(segment.sample(3.0).unwrap(), end);
    assert!(segment.sample(3.0 + 1e-10).is_err());
    assert!(segment.sample(-1e-10).is_err());
    assert!(segment.sample(f64::NAN).is_err());
    assert!(TrajectoryExecutor::new(0.0, end).is_err());
}

#[test]
fn live_retargets_match_actual_position_velocity_acceleration_and_jerk() {
    let initial = Jet::at_rest([-2.3, 0.1]);
    let first_goal = [-1.8, -0.2];
    let reference = SepticSegment::new(initial, Jet::at_rest(first_goal), 3.0).unwrap();
    for retarget_time in [0.0_f64, 0.001, 0.7, 1.9, 2.999, 3.0, 4.0] {
        let mut executor = TrajectoryExecutor::new(0.0, initial).unwrap();
        executor.retarget(0.0, first_goal, 3.0).unwrap();
        let expected = reference.sample(retarget_time.min(3.0)).unwrap();
        assert_eq!(
            executor.retarget(retarget_time, [-10.0, 0.0], 2.0).unwrap(),
            expected
        );
        assert_eq!(executor.advance(retarget_time).unwrap(), expected);
        let continuation = SepticSegment::new(expected, Jet::at_rest([-10.0, 0.0]), 2.0).unwrap();
        let sample_time = retarget_time + 0.43;
        close_jet(
            executor.advance(sample_time).unwrap(),
            continuation.sample(sample_time - retarget_time).unwrap(),
            1e-11,
        );
        assert_eq!(
            executor.advance(retarget_time + 2.0).unwrap(),
            Jet::at_rest([-10.0, 0.0])
        );
        assert_eq!(
            executor.advance(retarget_time + 20.0).unwrap(),
            Jet::at_rest([-10.0, 0.0])
        );
        assert_eq!(executor.end_time(), None);
    }
}

#[test]
fn output_depends_on_command_clock_not_observation_cadence() {
    let mut sparse = TrajectoryExecutor::new(0.0, Jet::at_rest([-3.0, 0.0])).unwrap();
    let mut dense = sparse.clone();
    for engine in [&mut sparse, &mut dense] {
        engine.retarget(0.0, [-1.8, 0.5], 1.7).unwrap();
    }
    for i in 1..37 {
        dense.advance(i as f64 / 100.0).unwrap();
    }
    assert_eq!(
        sparse.retarget(0.37, [-10.0, 0.0], 4.0).unwrap(),
        dense.retarget(0.37, [-10.0, 0.0], 4.0).unwrap()
    );
    for i in 38..97 {
        dense.advance(i as f64 / 100.0).unwrap();
    }
    assert_eq!(sparse.advance(0.97).unwrap(), dense.advance(0.97).unwrap());
}

#[test]
fn rejected_commands_preserve_the_entire_active_future() {
    let mut executor = TrajectoryExecutor::new(10.0, Jet::at_rest([-3.0, 0.0])).unwrap();
    executor.retarget(10.0, [-1.0, 1.0], 2.0).unwrap();
    executor.advance(10.5).unwrap();
    let expected = executor.clone();
    for (time, goal, duration) in [
        (10.4, [0.0, 0.0], 1.0),
        (11.0, [f64::NAN, 0.0], 1.0),
        (11.0, [0.0, 0.0], 0.0),
        (11.0, [0.0, 0.0], -1.0),
        (11.0, [0.0, 0.0], f64::INFINITY),
        (11.0, [0.0, 0.0], 1e-20),
        (f64::INFINITY, [0.0, 0.0], 1.0),
        (f64::MAX, [0.0, 0.0], f64::MAX),
        (11.0, [f64::MAX, 0.0], 1e-5),
    ] {
        assert!(executor.retarget(time, goal, duration).is_err());
        assert_eq!(executor.state(), expected.state());
        assert_eq!(executor.time(), expected.time());
        assert_eq!(executor.end_time(), expected.end_time());
        assert_eq!(
            executor.clone().advance(11.3).unwrap(),
            expected.clone().advance(11.3).unwrap()
        );
    }
    assert!(executor.advance(10.49).is_err());
    assert!(executor.advance(f64::NAN).is_err());
    assert_eq!(executor.state(), expected.state());
    assert_eq!(executor.time(), expected.time());
}

#[test]
fn absolute_deadline_rounding_uses_one_consistent_span() {
    let start = 1e16;
    let mut executor = TrajectoryExecutor::new(start, Jet::at_rest([0.0, 0.0])).unwrap();
    assert!(executor.retarget(start, [1.0, 0.0], 0.5).is_err());
    executor.retarget(start, [-10.0, 0.0], 3.0).unwrap();
    let end = executor.end_time().unwrap();
    assert_eq!(end - start, 4.0);
    let reference =
        SepticSegment::new(Jet::at_rest([0.0, 0.0]), Jet::at_rest([-10.0, 0.0]), 4.0).unwrap();
    assert_eq!(
        executor.advance(start + 2.0).unwrap(),
        reference.sample(2.0).unwrap()
    );
    assert_eq!(executor.advance(end).unwrap(), Jet::at_rest([-10.0, 0.0]));
}

#[test]
fn shared_knot_jets_make_score_joins_and_endpoint_holds_explicit() {
    let middle = Jet {
        position: [-2.0, 0.0],
        velocity: [-0.4, 0.1],
        acceleration: [0.3, -0.2],
        jerk: [0.1, 0.5],
    };
    let knots = vec![
        TrajectoryKnot {
            time: 1.0,
            jet: Jet::at_rest([-1.75, 0.3]),
        },
        TrajectoryKnot {
            time: 3.0,
            jet: middle,
        },
        TrajectoryKnot {
            time: 8.0,
            jet: Jet::at_rest([-10.0, 0.0]),
        },
    ];
    let score = TrajectoryScore::new(knots.clone()).unwrap();
    let left = SepticSegment::new(knots[0].jet, middle, 2.0).unwrap();
    let right = SepticSegment::new(middle, knots[2].jet, 5.0).unwrap();
    assert_eq!(score.sample(3.0).unwrap(), middle);
    assert_eq!(left.end(), right.start());
    close_jet(score.sample(2.7).unwrap(), left.sample(1.7).unwrap(), 1e-12);
    close_jet(
        score.sample(3.2).unwrap(),
        right.sample(0.2).unwrap(),
        1e-12,
    );
    assert_eq!(score.sample(-100.0).unwrap(), knots[0].jet);
    assert_eq!(score.sample(100.0).unwrap(), knots[2].jet);
    assert_eq!(score.knots(), knots);
    assert!(score.sample(f64::INFINITY).is_err());
    let mut nonstationary = knots.clone();
    nonstationary[2].jet.velocity[0] = 1.0;
    assert!(TrajectoryScore::new(nonstationary).is_err());
    let mut repeated = knots;
    repeated[1].time = repeated[0].time;
    assert!(TrajectoryScore::new(repeated).is_err());
    assert!(TrajectoryScore::new(Vec::new()).is_err());
}

#[test]
fn conjugation_commutes_with_execution_and_shared_wire_types_round_trip() {
    fn conjugate(mut jet: Jet) -> Jet {
        for item in [
            &mut jet.position,
            &mut jet.velocity,
            &mut jet.acceleration,
            &mut jet.jerk,
        ] {
            item[1] = -item[1];
        }
        jet
    }
    let start = Jet::at_rest([-2.1, 0.2]);
    let mut a = TrajectoryExecutor::new(0.0, start).unwrap();
    let mut b = TrajectoryExecutor::new(0.0, conjugate(start)).unwrap();
    for (time, target, duration) in [(0.0, [-1.8, 0.7], 2.0), (0.6, [-10.0, -0.1], 4.0)] {
        a.retarget(time, target, duration).unwrap();
        b.retarget(time, [target[0], -target[1]], duration).unwrap();
        close_jet(
            b.advance(time + 0.3).unwrap(),
            conjugate(a.advance(time + 0.3).unwrap()),
            1e-13,
        );
    }
    let knot = TrajectoryKnot {
        time: a.time(),
        jet: a.state(),
    };
    let text = serde_json::to_string(&knot).unwrap();
    let decoded: TrajectoryKnot = serde_json::from_str(&text).unwrap();
    close_jet(decoded.jet, knot.jet, 1e-15);
    assert_eq!(decoded.time, knot.time);
    assert_eq!(TRAJECTORY_VERSION, "trajectory/1");
}

#[test]
fn representability_validation_includes_derivatives_and_translated_hulls() {
    let zero = Jet::at_rest([0.0, 0.0]);
    assert!(SepticSegment::new(zero, zero, f64::from_bits(1)).is_err());
    assert!(SepticSegment::new(zero, Jet::at_rest([f64::MAX, 0.0]), 0.1).is_err());
    assert!(SepticSegment::new(
        Jet::at_rest([-f64::MAX, 0.0]),
        Jet::at_rest([f64::MAX, 0.0]),
        1.0
    )
    .is_err());
    let huge_duration_rest = SepticSegment::new(zero, zero, f64::MAX).unwrap();
    assert_eq!(huge_duration_rest.sample(f64::MAX * 0.5).unwrap(), zero);
    let mut nonfinite = zero;
    nonfinite.jerk[1] = f64::INFINITY;
    assert!(SepticSegment::new(zero, nonfinite, 1.0).is_err());
}
