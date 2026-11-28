use num_complex::Complex64;
use runtime_core::patchbay_tutorial::{command, location_command};

#[test]
fn shape_hold_only_yields_early_for_substantial_headroom() {
    use runtime_core::patchbay_tutorial::shape_retarget_due;
    assert!(!shape_retarget_due(9, 2, 31));
    assert!(shape_retarget_due(9, 1, 31));
    assert!(shape_retarget_due(9, 8, 32));
    assert!(!shape_retarget_due(9, 9, 32));
    assert!(!shape_retarget_due(9, 10, 32));
}

#[test]
fn waypoint_can_leave_a_regular_chart_without_scale_and_turn_response() {
    use runtime_core::patchbay_tutorial::{waypoint_physics_step, waypoint_reachable};
    let start = Complex64::new(1.4, 0.0);
    let target = start + Complex64::new(-0.0002, 0.0);
    let observation = runtime_core::model_io::player_location_observation(
        start, (0.0, 0.0), &Default::default(),
    );
    assert_eq!(observation[8], 0.0);
    let step = waypoint_physics_step(start, [0.0; 2], target, 0.075, 0.005)
        .unwrap().expect("Map Surface navigation uses the regular metric");
    assert!(step.end[0] < start.re);
    assert_eq!(step.command.requested, [0.0; 2]);
    assert!(waypoint_reachable(start, [0.0; 2], target, 0.005, 600));
    let irregular = Complex64::new(-0.753, 0.147);
    assert!(waypoint_physics_step(irregular, [0.0; 2], irregular, 0.075, 0.005)
        .unwrap().is_none());
}

#[test]
fn relationship_rank_input_excludes_same_band_and_keeps_abstention_margin() {
    use runtime_core::patchbay_tutorial::relationship_rank_input;
    let mut scores = [-2.0; 37];
    scores[0] = 10.0;
    scores[3 * 6 + 2] = 1.0;
    scores[36] = 2.0;
    let mut evidence = [[0.0; 3]; 6];
    evidence[3] = [0.9, 0.8, 0.2];
    evidence[2] = [0.7, 0.2, 0.6];
    let (pair, input) =
        relationship_rank_input([0.9, 0.8], 0.01, 0.2, [7, 5], evidence, scores).unwrap();
    assert_eq!(pair, [3, 2]);
    assert_eq!(input, [0.9, 0.8, 0.01, 0.2, 7.0, 5.0, -1.0, 0.8, 0.6, 0.7]);
}

#[test]
fn attack_band_evidence_distinguishes_tempo_roles_and_ignores_static_energy() {
    use runtime_core::patchbay_tutorial::{attack_band_evidence, ATTACK_BAND_WINDOW};
    let dt = 1024.0 / 48_000.0;
    let window: Vec<_> = (0..ATTACK_BAND_WINDOW)
        .map(|tick| {
            let t = std::f64::consts::TAU * tick as f64 * dt;
            [0.0, 1.0 + (1.5 * t).cos(), 100.0, 1.0 + (2.0 * t).sin(), 0.0, 0.0]
        })
        .collect();
    let rows = attack_band_evidence(&window, [1.5, 2.0]).unwrap();
    assert!(rows[1][1] > 0.99 && rows[1][2] < 0.01);
    assert!(rows[3][2] > 0.99 && rows[3][1] < 0.01);
    assert!(rows[2][0] < 1e-12);
    assert!(attack_band_evidence(&window[1..], [1.5, 2.0]).is_none());
    assert!(attack_band_evidence(&vec![[0.0; 6]; ATTACK_BAND_WINDOW], [1.5, 2.0]).is_none());
}

#[test]
fn attack_clock_interpolates_crossing_and_expires_on_silence() {
    use runtime_core::patchbay_tutorial::AttackClock;
    let mut clock = AttackClock::new(2.0).unwrap();
    for tick in 0..20 {
        let amplitude = if tick == 1 { 1.0 } else { 0.0 };
        assert!(clock.observe(tick as f64 / 10.0, amplitude).is_none());
    }
    let (phase, hz) = clock.observe(2.0, 0.64).unwrap();
    assert!((phase - std::f64::consts::TAU * 0.1).abs() < 1e-12);
    assert_eq!(hz, 2.0);
    for tick in 21..27 {
        assert!(clock.observe(tick as f64 / 10.0, 0.0).is_some());
    }
    assert!(clock.observe(2.7, 0.0).is_none());
    assert!(clock.observe(0.1, 1.0).is_none());
}

#[test]
fn rotating_bindings_can_cancel_or_reinforce_without_rebinding() {
    use runtime_core::patchbay_tutorial::rotating_command;
    let rows = Some([[1.0, 0.0], [0.0, 1.0]]);
    let canceled = rotating_command(rows, [[0.0, 1.0], [0.0, -1.0]], [0.5, 0.5], 1.0).unwrap();
    assert_eq!(canceled.requested, [0.0, 0.0]);
    let reinforced = rotating_command(rows, [[0.0, 1.0]; 2], [0.5, 0.5], 1.0).unwrap();
    assert_eq!(reinforced.achievable, [0.0, 1.0]);
    let solo = rotating_command(rows, [[0.0, 1.0], [1.0, 0.0]], [0.5, 0.0], 1.0).unwrap();
    assert_eq!(solo.achievable, [0.0, 0.5]);
}

#[test]
fn moving_rotating_reference_measures_reinforcement_on_both_axes() {
    use runtime_core::patchbay_tutorial::rotating_reference_step;
    let origin = Complex64::new(-0.7569, 0.1439);
    let phases = [[0.0003, 0.0004]; 2];
    let step = rotating_reference_step(origin, phases, [1.0; 2], 0.15, 0.005).unwrap();
    assert!(!step.command.limited);
    let measured = step.measured.unwrap();
    for (actual, expected) in measured.into_iter().zip([0.0006, 0.0008]) {
        assert!((actual - expected).abs() < 1e-7);
    }
    let canceled = rotating_reference_step(
        origin,
        [phases[0], [-0.0003, -0.0004]],
        [1.0; 2],
        0.15,
        0.005,
    )
    .unwrap();
    assert_eq!(canceled.end, [origin.re, origin.im]);
    assert!(canceled
        .measured
        .unwrap()
        .into_iter()
        .all(|v| v.abs() < 1e-12));
}

#[test]
fn advancing_reference_preserves_a_muted_effect_to_first_order() {
    use runtime_core::patchbay_tutorial::reference_step;
    let mut c = Complex64::new(-0.7569, 0.1439);
    for _ in 0..24 {
        let step = reference_step(c, [1.0, 1.0], [0.0, 1.0], 0.15, 0.005).unwrap();
        let [scale, turn] = step.measured.unwrap();
        assert!(turn > 0.0);
        assert!((step.command.achievable[1] - turn).abs() < 0.005 * turn);
        assert!(scale.abs() < 0.005 * turn);
        c = Complex64::new(step.end[0], step.end[1]);
    }
}

#[test]
fn fixed_bindings_isolate_effects_and_share_the_speed_budget() {
    let rows = [[2.0, 1.0], [-1.0, 2.0]];
    let scale = command(Some(rows), [1.0, -1.0], [1.0, 0.0], 1.0).unwrap();
    assert!((scale.achievable[0] - 1.0).abs() < 1e-12);
    assert!(scale.achievable[1].abs() < 1e-12);
    let both = command(Some(rows), [1.0, -1.0], [1.0, 1.0], 0.1).unwrap();
    assert!(both.limited);
    assert!((both.velocity[0].hypot(both.velocity[1]) - 0.1).abs() < 1e-12);
    assert!((both.achievable[0] + both.achievable[1]).abs() < 1e-12);
    let gap = command(None, [1.0, 0.0], [1.0, 0.0], 1.0).unwrap();
    assert!(!gap.available);
    assert_eq!(gap.achievable, [0.0; 2]);
}

#[test]
fn location_command_reports_real_branch_availability() {
    let resolved = location_command(
        Complex64::new(-0.7569, 0.1439),
        [0.0, -1.0],
        [1.0, 1.0],
        1.0,
    )
    .unwrap();
    assert!(resolved.available && resolved.limited);
    assert_eq!(resolved.achievable[0], 0.0);
    assert!(resolved.achievable[1] < 0.0);

    let unavailable =
        location_command(Complex64::new(0.0, 0.0), [1.0, 1.0], [1.0, 1.0], 1.0).unwrap();
    assert!(!unavailable.available);
    assert_eq!(unavailable.requested, [1.0, 1.0]);
    assert_eq!(unavailable.velocity, [0.0, 0.0]);
}

#[test]
fn bounded_tracking_reduces_error_against_passive_physics() {
    use runtime_core::controls::{integrate_motion_controls, MotionControls};
    use runtime_core::manifold::ManifoldConfig;
    use runtime_core::model_io::player_location_observation;
    use runtime_core::patchbay_tutorial::tracking_controls;

    let origin = Complex64::new(-0.7569, 0.1439);
    let config = ManifoldConfig::default();
    for axis in 0..2 {
        let mut phases = [0.0; 2];
        phases[axis] = 0.00075;
        let mut errors = [0.0; 2];
        for (mode, error) in errors.iter_mut().enumerate() {
            let mut c = origin;
            let mut v = (0.0, 0.0);
            for _ in 0..48 {
                let command = location_command(c, phases, [1.0; 2], 0.15).unwrap();
                let controls = if mode == 0 {
                    MotionControls::default()
                } else {
                    tracking_controls(c, [v.0, v.1], &command, 0.005, &config).unwrap()
                };
                assert!((0.0..=1.0).contains(&controls.throttle));
                assert_eq!(controls.impulse, 0.0);
                let (end, new_v, _) =
                    integrate_motion_controls(c, v, &controls, 0.005, &config).unwrap();
                let multiplier = |parameter: Complex64| {
                    Complex64::ONE - (Complex64::ONE - parameter * 4.0).sqrt()
                };
                let measured = multiplier(c) / multiplier(end);
                let rate = measured.ln() / 0.005;
                assert_eq!(player_location_observation(end, new_v, &config)[8], 1.0);
                *error += (rate - Complex64::new(phases[0], phases[1])).norm_sqr();
                (c, v) = (end, new_v);
            }
        }
        eprintln!(
            "axis {axis} RMS rate error: {:?}",
            errors.map(|e| (e / 48.0).sqrt())
        );
        assert!(errors[1] < errors[0]);
    }
}

#[test]
fn tracking_holds_a_stationary_anchor_when_force_is_sufficient() {
    use runtime_core::controls::integrate_motion_controls;
    use runtime_core::patchbay_tutorial::tracking_controls;

    let c = Complex64::new(-0.7569, 0.1439);
    let config = Default::default();
    let dt = 0.005;
    let command = location_command(c, [1.0; 2], [0.0; 2], 0.15).unwrap();
    let controls = tracking_controls(c, [0.0; 2], &command, dt, &config).unwrap();
    assert!(controls.throttle > 0.0 && controls.throttle < 1.0);
    let (end, velocity, _) =
        integrate_motion_controls(c, (0.0, 0.0), &controls, dt, &config).unwrap();
    assert_eq!(end, c);
    assert!(velocity.0.hypot(velocity.1) < 1e-14);
}

#[test]
fn relationship_source_keeps_ratio_fixed_through_drift_and_restoration() {
    use runtime_core::patchbay_tutorial::relationship_source;
    use std::f64::consts::TAU;

    let observe = |theta, drift| {
        relationship_source([Some(3.0 * theta), Some(4.0 * theta + drift)], [4, 3]).unwrap()
    };
    let locked = observe(0.1, 0.0);
    for theta in [0.7, 1.0, 2.0, TAU] {
        let restored = observe(theta, 0.0);
        assert!((restored[0] - locked[0]).abs() < 1e-12);
        assert!((restored[1] - locked[1]).abs() < 1e-12);
    }
    let drifted = observe(1.0, 0.2);
    assert!((drifted[1] - (-0.6_f64).sin()).abs() < 1e-12);
    let wrapped = relationship_source([Some(3.0 + TAU), Some(4.2 - TAU)], [4, 3]).unwrap();
    assert!((wrapped[1] - drifted[1]).abs() < 1e-12);
    assert_eq!(relationship_source([Some(0.0), None], [4, 3]), None);
    assert_eq!(relationship_source([Some(0.0); 2], [0, 3]), None);
}

#[test]
fn relationship_shape_changes_turn_only_and_restores_the_original_gesture() {
    use runtime_core::patchbay_tutorial::{
        relationship_shaped_location_command, rotating_location_command, RelationshipShape,
    };

    let c = Complex64::new(-0.7569, 0.1439);
    let vectors = [[0.0001, 0.0002], [0.0002, 0.0001]];
    let gains = [0.4, 0.7];
    let original = rotating_location_command(c, vectors, gains, 0.15).unwrap();
    let mut shape = RelationshipShape {
        phases: [Some(3.0), Some(4.0)],
        coefficients: [4, 3],
        reference_phase: 0.0,
        depth: 0.8,
    };
    let restored = relationship_shaped_location_command(c, vectors, gains, 0.15, shape).unwrap();
    assert_eq!(restored.requested, original.requested);
    shape.phases[1] = Some(4.0 + std::f64::consts::PI / 3.0);
    let drifted = relationship_shaped_location_command(c, vectors, gains, 0.15, shape).unwrap();
    assert_eq!(drifted.requested[0], original.requested[0]);
    assert!((drifted.requested[1] - 0.2 * original.requested[1]).abs() < 1e-15);
    shape.phases[1] = None;
    assert!(relationship_shaped_location_command(c, vectors, gains, 0.15, shape).is_none());
}

#[test]
fn relationship_articulation_fades_stale_phase_and_recovers_its_original_reference() {
    use runtime_core::patchbay_tutorial::RelationshipArticulation;
    let mut articulation = RelationshipArticulation::new([4, 3], 0.8).unwrap();
    assert_eq!(articulation.update([None, Some(0.5)]), 1.0);
    for i in 0..120 {
        assert_eq!(
            articulation.update([Some(0.0), Some(f64::from(i) * 0.3)]),
            1.0
        );
    }
    articulation.update([None, None]);
    for i in 0..100 {
        let theta = f64::from(i) * 0.2;
        assert_eq!(
            articulation.update([Some(3.0 * theta), Some(4.0 * theta)]),
            1.0
        );
    }
    let flattened = articulation.update([Some(3.0), Some(4.0 + std::f64::consts::PI / 3.0)]);
    assert!((flattened - 0.2).abs() < 1e-12);
    assert_eq!(articulation.update([Some(3.0), None]), flattened);
    let mut previous = flattened;
    for _ in 0..20 {
        let next = articulation.update([Some(3.0), None]);
        assert!(next >= previous && next - previous < 0.08);
        previous = next;
    }
    assert_eq!(previous, 1.0);
    let drift = [Some(3.0), Some(4.0 + std::f64::consts::PI / 3.0)];
    for _ in 0..20 {
        let next = articulation.update(drift);
        assert!(next <= previous && previous - next < 0.08);
        previous = next;
    }
    assert_eq!(previous, flattened);
    assert_eq!(articulation.update([Some(6.0), Some(8.0)]), 1.0);
}

#[test]
fn relationship_depth_can_change_without_relearning_the_phase_reference() {
    use runtime_core::patchbay_tutorial::{relationship_depth_probes, RelationshipArticulation};
    let mut relation = RelationshipArticulation::new([4, 3], 0.0).unwrap();
    for _ in 0..100 {
        relation.update([Some(0.0); 2]);
    }
    let drift = [Some(0.0), Some(std::f64::consts::PI / 3.0)];
    assert_eq!(relation.update(drift), 1.0);
    assert_eq!(relation.effective_deviation(), 1.0);
    let mut evidence = [0.0; 16];
    evidence[15] = relation.effective_deviation();
    let probes = relationship_depth_probes(evidence, 0.5).unwrap();
    assert_eq!(&probes[..2], &[0.0, 1.0]);
    assert_eq!(&probes[30..], &[1.0, 0.5]);
    assert!(relation.retarget_depth(0.5));
    assert!(!relation.retarget_depth(f64::NAN));
    assert_eq!(relation.flattening(), 1.0);
    let first = relation.update(drift);
    assert!(first > 0.9 && first < 1.0);
    for _ in 0..20 {
        relation.update(drift);
    }
    assert_eq!(relation.flattening(), 0.5);
    assert_eq!(relation.update([Some(0.0); 2]), 1.0);
}

#[test]
fn rms_excursion_is_optional_and_never_exceeds_base() {
    use runtime_core::patchbay_tutorial::envelope_excursion;
    assert_eq!(envelope_excursion(0.25, 0.0, 0.0), Some(0.25));
    assert_eq!(envelope_excursion(0.25, 1.0, 0.0), Some(0.0));
    assert_eq!(envelope_excursion(0.25, 0.5, 0.5), Some(0.1875));
    assert_eq!(envelope_excursion(0.25, 1.0, 2.0), Some(0.25));
    assert_eq!(envelope_excursion(0.25, 1.5, 0.5), None);
}

#[test]
fn display_offset_changes_only_the_bound_phase_vector() {
    use runtime_core::patchbay_tutorial::{display_phase_vector, relationship_source};

    let raw = [Some(0.4), Some(1.1)];
    let relationship = relationship_source(raw, [4, 3]);
    let [x, y] = display_phase_vector(raw[0], 0.0);
    let [shifted_x, shifted_y] = display_phase_vector(raw[0], std::f64::consts::FRAC_PI_2);
    assert!((shifted_x + y).abs() < 1e-15);
    assert!((shifted_y - x).abs() < 1e-15);
    assert_eq!(display_phase_vector(None, 0.9), [0.0, 0.0]);
    assert_eq!(relationship_source(raw, [4, 3]), relationship);
}

#[test]
fn waypoint_lesson_reaches_nearby_anchors_and_settles() {
    use runtime_core::patchbay_tutorial::waypoint_physics_step;
    let origin = Complex64::new(-0.7569, 0.1439);
    for delta in [
        Complex64::new(0.0003, 0.0),
        Complex64::new(-0.0003, 0.0002),
        Complex64::new(0.0, -0.0003),
    ] {
        let target = origin + delta;
        let mut c = origin;
        let mut v = [0.0; 2];
        for _ in 0..500 {
            let step = waypoint_physics_step(c, v, target, 0.075, 0.005)
                .unwrap()
                .unwrap();
            assert!((0.0..=1.0).contains(&step.throttle));
            assert!(step.command.velocity[0].hypot(step.command.velocity[1]) <= 0.075 + 1e-12);
            c = Complex64::new(step.end[0], step.end[1]);
            v = step.velocity;
        }
        assert!((c - target).norm() < 1e-7);
        assert!(v[0].hypot(v[1]) < 1e-6);
    }
}

#[test]
fn changing_interpretation_takes_the_short_arc_and_retargets_from_current_value() {
    use runtime_core::patchbay_tutorial::{GestureInterpretation, GestureTransition};
    let initial = GestureInterpretation {
        rotating_mix: 0.0,
        offsets: [3.0, 0.0],
    };
    let final_view = GestureInterpretation {
        rotating_mix: 1.0,
        offsets: [-3.0, 0.4],
    };
    let mut transition = GestureTransition::new(initial, 0.25).unwrap();
    assert!(transition.retarget(final_view));
    assert_eq!(transition.advance(0.0), Some(initial));
    let midpoint = transition.advance(0.125).unwrap();
    assert!((midpoint.offsets[0] - std::f64::consts::PI).abs() < 1e-12);
    assert_eq!(midpoint.rotating_mix, 0.5);
    assert!(transition.retarget(initial));
    assert_eq!(transition.advance(0.0), Some(midpoint));
    assert_eq!(transition.advance(0.25), Some(initial));
}

#[test]
fn routing_blend_interpolates_requested_effects_before_limiting() {
    use runtime_core::patchbay_tutorial::blended_physics_step;
    let c = Complex64::new(-0.7569, 0.1439);
    let step = blended_physics_step(
        c,
        [0.0; 2],
        [0.0003, 0.0004],
        [[0.0003, 0.0002], [0.0004, -0.0001]],
        [1.0; 2],
        0.5,
        0.15,
        0.005,
    )
    .unwrap()
    .unwrap();
    assert!((step.command.requested[0] - 0.0005).abs() < 1e-14);
    assert!((step.command.requested[1] - 0.00025).abs() < 1e-14);
    assert!((0.0..=1.0).contains(&step.throttle));
}

#[test]
fn kepler_articulation_keeps_equal_area_and_zero_mean_requested_rate() {
    use runtime_core::patchbay_tutorial::{
        display_phase_vector, kepler_display_vector, kepler_eccentric_anomaly,
    };
    use std::f64::consts::TAU;

    assert_eq!(
        kepler_display_vector(Some(1.2), 0.5, 0.0),
        Some(display_phase_vector(Some(1.2), 0.5))
    );
    assert_eq!(kepler_display_vector(None, 0.5, 0.7), Some([0.0; 2]));
    assert_eq!(kepler_display_vector(Some(1.2), 0.5, 1.0), None);
    for e in [0.2, 0.7, 0.95] {
        let mut sum = [0.0; 2];
        for i in 0..2048 {
            let mean = TAU * f64::from(i) / 2048.0;
            let anomaly = kepler_eccentric_anomaly(mean, e).unwrap();
            // The swept area from periapsis, divided by half the axes product.
            assert!((anomaly - e * anomaly.sin() - mean).abs() < 1e-13);
            let [x, y] = kepler_display_vector(Some(mean), 0.0, e).unwrap();
            assert!(x.hypot(y) <= 0.00075 + 1e-14);
            sum[0] += x;
            sum[1] += y;
        }
        assert!(sum[0].hypot(sum[1]) / 2048.0 < 1e-10);
    }
}

#[test]
fn oriented_source_shapes_can_separate_or_reinforce_without_increasing_excursion() {
    use runtime_core::patchbay_tutorial::shape_display_vector;
    use std::f64::consts::{FRAC_PI_2, PI};
    let source = [0.0004, 0.0003];
    assert_eq!(shape_display_vector(source, 1.0, 0.0), Some(source));
    let line = shape_display_vector(source, 0.0, 0.0).unwrap();
    let normal = shape_display_vector(source, 0.0, FRAC_PI_2).unwrap();
    let opposite = shape_display_vector(source, 0.0, PI).unwrap();
    assert!(line[0] > 0.0 && line[1] == 0.0);
    assert!(normal[0].abs() < 1e-15 && (normal[1] - line[0]).abs() < 1e-15);
    assert!((opposite[0] + line[0]).abs() < 1e-15);
    assert!(opposite[1].abs() < 1e-15);
    for aspect in [0.0, 0.25, 1.0] {
        let [x, y] = shape_display_vector(source, aspect, 2.3).unwrap();
        assert!(x.hypot(y) <= source[0].hypot(source[1]) + 1e-15);
    }
    assert!(shape_display_vector(source, 1.1, 0.0).is_none());
}

#[test]
fn force_limited_gesture_preserves_scale_and_turn_ratio_when_feasible() {
    use runtime_core::model_io::fixed_point_inverse_response;
    use runtime_core::patchbay_tutorial::physics_step;

    let c = Complex64::new(-0.7569, 0.1439);
    let step = physics_step(c, [0.0; 2], [0.0006, -0.0004], [1.0; 2], 0.15, 0.005)
        .unwrap()
        .unwrap();
    let [vx, vy] = step.velocity;
    let response = fixed_point_inverse_response(c).unwrap() * Complex64::new(vx, vy);
    let [scale, turn] = step.command.requested;
    assert!(response.re > 0.0 && response.re < scale);
    assert!((response.im / response.re - turn / scale).abs() < 1e-9);
    assert!(step.throttle > 0.999 && step.throttle <= 1.0);
}

#[test]
fn pair_support_counts_evidence_independently_of_oscillator_values() {
    use runtime_core::patchbay_tutorial::{pair_support, GAIN_WINDOW_TICKS};
    let mut present = [1; GAIN_WINDOW_TICKS];
    present[..8].fill(0);
    assert_eq!(pair_support(&present), Some(0.75));
    assert_eq!(pair_support(&present[..31]), None);
    present[0] = 2;
    assert_eq!(pair_support(&present), None);
}

#[test]
fn guarded_physics_preserves_the_last_valid_state_at_a_boundary() {
    use runtime_core::model_io::player_location_observation;
    use runtime_core::patchbay_tutorial::physics_step;
    let dt = 0.005;
    let mut c = Complex64::new(-0.7563, 0.1437);
    let mut velocity = [0.0; 2];

    let mut refusals = 0;
    let mut reduced = 0;
    for tick in 0..200 {
        let time = f64::from(tick) * dt;
        let scale = 0.0005 * (time / 0.15).min(1.0) * (std::f64::consts::TAU * 2.0 * time).sin();
        let Some(step) = physics_step(c, velocity, [scale, 0.0], [1.0; 2], 0.15, dt).unwrap()
        else {
            refusals += 1;
            continue;
        };
        reduced += usize::from(step.command.limited);
        c = Complex64::new(step.end[0], step.end[1]);
        velocity = step.velocity;
        let observation =
            player_location_observation(c, (velocity[0], velocity[1]), &Default::default());
        assert_eq!(observation[8], 1.0);
    }
    eprintln!("Rejected {refusals} of 200 ticks while retaining a valid anchor");
    eprintln!("Reduced {reduced} of 200 ticks");
    assert_eq!(refusals, 0);
    assert!(reduced > 0 && reduced < 200);
}

#[test]
fn excursion_feedback_responds_to_geometry_limits_below_full_throttle() {
    use runtime_core::patchbay_tutorial::ExcursionFeedback;
    let mut feedback = ExcursionFeedback::default();
    feedback.observe(0.4, true, 0.02);
    let reduced = feedback.fraction();
    assert!(reduced > 0.0 && reduced < 1.0);
    feedback.observe(0.4, false, 0.02);
    assert!(feedback.fraction() > reduced && feedback.fraction() < 1.0);
}

#[test]
fn reprise_match_expires_if_source_pair_cannot_resume() {
    use runtime_core::patchbay_tutorial::RepriseMemory;
    let mut memory = RepriseMemory::default();
    assert!(!memory.recall_ready(0.0, true, false));
    assert!(memory.recall_ready(0.5, false, true));
    assert!(!memory.recall_ready(0.6, false, true));
    assert!(!memory.recall_ready(1.0, true, false));
    assert!(!memory.recall_ready(2.6, false, true));
}

#[test]
fn repeated_reprise_matches_allow_more_time_for_source_reassociation() {
    use runtime_core::patchbay_tutorial::RepriseMemory;
    let mut memory = RepriseMemory::default();
    for time in [0.0, 0.02, 0.04] {
        assert!(!memory.recall_ready(time, true, false));
    }
    assert!(memory.recall_ready(2.3, false, true));
    assert!(!memory.recall_ready(3.0, true, false));
    assert!(!memory.recall_ready(4.6, false, true));
}

#[test]
fn reprise_keeps_level_from_the_matched_phrase_while_sources_recover() {
    use runtime_core::features::{BaseFeature, BASE_FEATURES_PER_FRAME};
    use runtime_core::patchbay_tutorial::{RepriseMemory, REPRISE_WINDOW_TICKS};
    let mut memory = RepriseMemory::default();
    let mut frame = [0.0; BASE_FEATURES_PER_FRAME];
    for level in [0.4, 0.2] {
        frame[BaseFeature::RmsEnergy as usize] = level;
        for _ in 0..REPRISE_WINDOW_TICKS {
            memory.observe(&frame, true);
        }
    }
    assert!(!memory.recall_ready(1.0, true, false));
    memory.observe(&[0.0; BASE_FEATURES_PER_FRAME], false);
    assert!(memory.recall_ready(1.2, false, true));
    assert!((memory.matched_log_level().unwrap() - 0.5_f64.ln()).abs() < 1e-12);
}
