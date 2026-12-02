use std::f64::consts::{PI, TAU};

use num_complex::Complex64;
use runtime_core::project_map_drive::{DriveAxis, DriveSample};
use runtime_core::project_scale_twist::{
    certify_complex_bounds, resolve, to_complex, to_coordinates, ScaleTwistAxis,
};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.17e} != {expected:.17e}"
    );
}

fn multiplier(c: [f64; 2]) -> Complex64 {
    1.0 - (1.0 - 4.0 * Complex64::new(c[0], c[1])).sqrt()
}

fn sample(id: &str, axis: DriveAxis, amount: f64) -> DriveSample {
    DriveSample {
        route_id: id.into(),
        source_id: format!("source.{id}"),
        axis,
        amount,
    }
}

#[test]
fn chart_round_trip_retains_the_marked_branch_and_observables() {
    for c in [
        [-1.0, 0.0],
        [-0.745, 0.186],
        [-0.745, -0.186],
        [0.3, 0.6],
        [0.3, -0.6],
        [1.5, 0.3],
        [-10.0, 2.0],
    ] {
        let w = to_coordinates(c).unwrap();
        assert!(w[0] < 0.0 && -TAU < w[1] && w[1] < 0.0);
        let m = multiplier(c);
        close(w[0], -m.norm().ln(), 2e-15);
        let inverse_phase = Complex64::from_polar(1.0, w[1]);
        assert!((inverse_phase - m.conj() / m.norm()).norm() < 2e-15);
        let restored = to_complex(w).unwrap();
        close(restored[0], c[0], 2e-14);
        close(restored[1], c[1], 2e-14);
        let restored_w = to_coordinates(restored).unwrap();
        close(restored_w[0], w[0], 2e-15);
        close(restored_w[1], w[1], 2e-15);
    }
}

#[test]
fn negative_real_multiplier_has_no_principal_angle_seam() {
    let below = to_coordinates([-1.0, -1e-10]).unwrap();
    let center = to_coordinates([-1.0, 0.0]).unwrap();
    let above = to_coordinates([-1.0, 1e-10]).unwrap();
    assert!(below[1] < -PI && above[1] > -PI);
    assert_eq!(center[1], -PI);
    assert!(above[1] - below[1] < 2e-10);
    assert_eq!(to_coordinates([-1.0, -0.0]).unwrap(), center);
    assert_eq!(to_complex([center[0], -PI]).unwrap()[1], 0.0);
}

#[test]
fn rejects_neutral_attracting_branch_cut_and_nonfinite_values() {
    for c in [
        [-0.75, 0.0],
        [0.0, 0.0],
        [0.25, 0.0],
        [0.5, 0.0],
        [f64::NAN, 0.0],
        [0.0, f64::INFINITY],
    ] {
        assert!(to_coordinates(c).is_err(), "accepted {c:?}");
    }
    for w in [
        [0.0, -PI],
        [0.1, -PI],
        [-0.1, 0.0],
        [-0.1, -TAU],
        [-0.1, PI],
        [-0.1, -3.0 * PI],
        [-0.5, -0.1],
        [-0.5, -TAU + 0.1],
        [-1000.0, -PI],
        [f64::NAN, -PI],
        [-0.1, f64::NEG_INFINITY],
        [-1e-20, -PI],
    ] {
        assert!(to_complex(w).is_err(), "accepted {w:?}");
    }
    assert!(to_complex([-0.5, -0.1]).unwrap_err().contains("half-plane"));
    assert!(to_complex([-0.1, PI]).unwrap_err().contains("lift"));
}

#[test]
fn exact_additive_effects_match_finite_multiplier_laws() {
    let c = [-1.2, 0.15];
    let scale = -0.07;
    let twist = 0.17;
    let frame = resolve(
        c,
        &[
            sample("scale", DriveAxis::Scale, scale),
            sample("twist", DriveAxis::Turn, twist),
        ],
    )
    .unwrap();
    let actual_multiplier = multiplier(frame.resolved_c);
    let expected_multiplier = multiplier(c) * Complex64::new(-scale, -twist).exp();
    assert!((actual_multiplier - expected_multiplier).norm() < 2e-15);
    close(
        -actual_multiplier.norm().ln(),
        frame.authored[0] + scale,
        2e-15,
    );
    let phase = actual_multiplier.conj() / actual_multiplier.norm();
    let initial = multiplier(c);
    let expected_phase = initial.conj() / initial.norm() * Complex64::from_polar(1.0, twist);
    assert!((phase - expected_phase).norm() < 2e-15);
    assert_eq!(frame.contributions[1].axis, ScaleTwistAxis::Twist);
    assert_eq!(frame.contributions[0].lower, frame.authored);
    assert_eq!(frame.contributions[1].upper, frame.resolved);
    assert_eq!(frame.contributions[0].lower_c, c);
    assert_eq!(frame.contributions[1].upper_c, frame.resolved_c);
}

#[test]
fn scale_and_twist_contours_preserve_the_other_observable_finitely() {
    let c = [-1.1, 0.2];
    let original = multiplier(c);
    let scale = resolve(c, &[sample("scale", DriveAxis::Scale, -0.1)]).unwrap();
    let scaled = multiplier(scale.resolved_c);
    assert!((scaled / original).im.abs() < 2e-15);
    close((scaled / original).re, 0.1_f64.exp(), 2e-15);
    let twist = resolve(c, &[sample("twist", DriveAxis::Turn, 0.2)]).unwrap();
    close(multiplier(twist.resolved_c).norm(), original.norm(), 2e-15);
    // This finite inverse map is measurably different from the historical
    // unit c-heading displacement with the same numeric route depth.
    let legacy =
        runtime_core::project_map_drive::resolve(c, &[sample("twist", DriveAxis::Turn, 0.2)])
            .unwrap();
    assert!((legacy.resolved[0] - twist.resolved_c[0]).abs() > 1e-3);
}

#[test]
fn signed_stacks_are_order_stable_and_both_views_share_actual_endpoints() {
    let samples = [
        sample("z", DriveAxis::Turn, -0.03),
        sample("a", DriveAxis::Scale, -0.04),
        sample("m", DriveAxis::Scale, 0.01),
    ];
    let mut reverse = samples.clone();
    reverse.reverse();
    let frame = resolve([-1.2, 0.15], &samples).unwrap();
    assert_eq!(resolve([-1.2, 0.15], &reverse).unwrap(), frame);
    assert_eq!(
        frame
            .contributions
            .iter()
            .map(|r| r.route_id.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "m", "z"]
    );
    let c = frame.complex_projection();
    assert_eq!(c.authored, frame.authored_c);
    assert_eq!(c.resolved, frame.resolved_c);
    assert_eq!(c.correction, [0.0, 0.0]);
    assert_eq!(c.scale_direction, None);
    assert_eq!(c.turn_direction, None);
    for (i, layer) in frame.contributions.iter().enumerate() {
        assert_eq!(c.contributions[i].lower, layer.lower_c);
        assert_eq!(c.contributions[i].upper, layer.upper_c);
        for axis in 0..2 {
            assert_eq!(
                c.contributions[i].delta[axis],
                layer.upper_c[axis] - layer.lower_c[axis]
            );
        }
        if i > 0 {
            assert_eq!(layer.lower, frame.contributions[i - 1].upper);
            assert_eq!(layer.lower_c, frame.contributions[i - 1].upper_c);
        }
    }
}

#[test]
fn zero_bypass_and_exact_cancellation_preserve_authored_c_bits() {
    let c = [-1.2345678901234, -0.0];
    for samples in [
        vec![],
        vec![
            sample("a", DriveAxis::Scale, 0.0),
            sample("b", DriveAxis::Turn, -0.0),
        ],
    ] {
        let resolved = resolve(c, &samples).unwrap().resolved_c;
        assert_eq!(resolved.map(f64::to_bits), c.map(f64::to_bits));
    }
    let samples = [
        sample("a", DriveAxis::Turn, 0.125),
        sample("b", DriveAxis::Turn, -0.125),
    ];
    let frame = resolve(c, &samples).unwrap();
    assert_eq!(frame.resolved, frame.authored);
    assert_eq!(frame.resolved_c.map(f64::to_bits), c.map(f64::to_bits));
    // The new chart always requires an authored observable. This intentionally
    // does not change historical v1 behavior outside the repelling chart.
    assert!(resolve([0.0, 0.0], &[]).is_err());
}

#[test]
fn rejects_an_invalid_intermediate_stack_even_when_later_routes_cancel_it() {
    let c = [-1.0, 0.0];
    let err = resolve(
        c,
        &[
            sample("a", DriveAxis::Scale, 1.0),
            sample("b", DriveAxis::Scale, -1.0),
        ],
    )
    .unwrap_err();
    assert!(err.contains("route a") && err.contains("Scale"));
    assert!(resolve(c, &[sample("a", DriveAxis::Turn, TAU)]).is_err());
    assert!(resolve(c, &[sample("a", DriveAxis::Scale, f64::NAN)]).is_err());
    assert!(resolve(
        c,
        &[
            sample("a", DriveAxis::Scale, 0.0),
            sample("a", DriveAxis::Turn, 0.0)
        ]
    )
    .is_err());
    assert!(resolve(c, &[sample("", DriveAxis::Scale, 0.0)]).is_err());
}

#[test]
fn whole_box_certificate_rejects_hidden_attracting_and_branch_regions() {
    certify_complex_bounds([-1.01, -0.01], [-0.99, 0.01]).unwrap();
    certify_complex_bounds([-0.746, 0.185], [-0.744, 0.187]).unwrap();
    // Valid corner values alone cannot justify a chart spanning the cardioid.
    assert!(certify_complex_bounds([-1.5, -0.5], [0.1, 0.5]).is_err());
    assert!(certify_complex_bounds([0.3, -0.1], [0.4, 0.1]).is_err());
    assert!(certify_complex_bounds([-0.75, 0.0], [-0.75, 0.0]).is_err());
    assert!(certify_complex_bounds([-0.9, 0.0], [-1.0, 0.0]).is_err());
}
