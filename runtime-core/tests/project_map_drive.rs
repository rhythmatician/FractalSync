use runtime_core::project_map_drive::{
    certify_frame_bounds, render_mandelbrot, resolve, viewport_for_points, DriveAxis, DriveSample,
    MandelbrotViewport,
};

fn sample(id: &str, axis: DriveAxis, amount: f64) -> DriveSample {
    DriveSample {
        route_id: id.into(),
        source_id: format!("source.{id}"),
        axis,
        amount,
    }
}

#[test]
fn projects_local_scale_and_turn_with_exact_signed_layers() {
    let c = [-0.745, 0.186];
    let frame = resolve(
        c,
        &[
            sample("low", DriveAxis::Scale, 0.02),
            sample("high", DriveAxis::Turn, -0.03),
        ],
    )
    .unwrap();
    let headings = runtime_core::model_io::fixed_point_effect_headings(
        num_complex::Complex64::new(c[0], c[1]),
    )
    .unwrap();
    assert_eq!(frame.scale_direction, Some([headings[0], headings[1]]));
    assert_eq!(frame.turn_direction, Some([headings[2], headings[3]]));
    assert_eq!(frame.contributions[0].route_id, "high");
    assert_eq!(frame.contributions[0].lower, c);
    assert_eq!(
        frame.contributions[0].delta,
        [-0.03 * headings[2], -0.03 * headings[3]]
    );
    assert_eq!(frame.contributions[1].lower, frame.contributions[0].upper);
    assert_eq!(frame.resolved, frame.contributions[1].upper);
    assert_eq!(frame.correction, [0.0, 0.0]);
    assert!(frame
        .contributions
        .iter()
        .any(|layer| layer.delta.iter().any(|v| *v < 0.0)));
}

#[test]
fn graph_order_never_changes_stack_or_resolved_rounding() {
    let samples = vec![
        sample("z", DriveAxis::Turn, 0.001),
        sample("b", DriveAxis::Scale, 0.2),
        sample("a", DriveAxis::Scale, -0.1),
    ];
    let mut permuted = samples.clone();
    permuted.reverse();
    assert_eq!(
        resolve([-1.1, 0.03], &samples).unwrap(),
        resolve([-1.1, 0.03], &permuted).unwrap()
    );
}

#[test]
fn moving_authored_path_reprojects_drive_instead_of_translating_old_areas() {
    let samples = [
        sample("scale", DriveAxis::Scale, 0.02),
        sample("turn", DriveAxis::Turn, 0.01),
    ];
    let before = resolve([-0.745, 0.186], &samples).unwrap();
    let after = resolve([-0.78, 0.22], &samples).unwrap();
    assert_ne!(before.scale_direction, after.scale_direction);
    assert_ne!(before.contributions[0].delta, after.contributions[0].delta);
    assert_eq!(after.contributions[0].lower, after.authored);
    assert_eq!(after.contributions[1].upper, after.resolved);
}

#[test]
fn zero_routes_are_neutral_without_a_valid_frame_and_nonzero_requests_fail_closed() {
    // The selected minus branch is attracting here. Do not silently substitute
    // the other fixed point or arbitrary Cartesian directions.
    let c = [0.0, 0.0];
    let frame = resolve(c, &[sample("zero", DriveAxis::Scale, 0.0)]).unwrap();
    assert_eq!(frame.resolved, c);
    assert_eq!(frame.scale_direction, None);
    assert_eq!(frame.contributions[0].delta, [0.0, 0.0]);
    assert!(resolve(c, &[sample("scale", DriveAxis::Scale, 0.01)])
        .unwrap_err()
        .contains("unavailable"));
    assert!(resolve([0.5, 0.0], &[sample("turn", DriveAxis::Turn, 0.1)]).is_err());
    // Cancelling requests still need a frame to display their individual areas.
    assert!(resolve(
        c,
        &[
            sample("a", DriveAxis::Scale, 0.1),
            sample("b", DriveAxis::Scale, -0.1)
        ]
    )
    .is_err());
}

#[test]
fn rejects_ambiguous_or_nonfinite_inputs_without_clipping() {
    assert!(resolve(
        [-1.0, 0.0],
        &[
            sample("a", DriveAxis::Scale, 0.1),
            sample("a", DriveAxis::Turn, 0.1)
        ]
    )
    .is_err());
    assert!(resolve([-1.0, 0.0], &[sample("a", DriveAxis::Scale, f64::NAN)]).is_err());
    assert!(resolve([f64::INFINITY, 0.0], &[]).is_err());
    assert!(resolve([-1.0, 0.0], &[sample("a", DriveAxis::Scale, 1.0e7)]).is_err());
}

#[test]
fn bounds_certificate_checks_whole_rectangles_and_strict_branch_domain() {
    let min = [-0.746, 0.185];
    let max = [-0.744, 0.187];
    certify_frame_bounds(min, max).unwrap();
    for i in 0..21 {
        for j in 0..21 {
            let c = [
                min[0] + (max[0] - min[0]) * f64::from(i) / 20.0,
                min[1] + (max[1] - min[1]) * f64::from(j) / 20.0,
            ];
            resolve(c, &[sample("test", DriveAxis::Scale, 0.01)]).unwrap();
        }
    }
    assert!(certify_frame_bounds([-0.01, -0.01], [0.01, 0.01]).is_err());
    assert!(certify_frame_bounds([0.3, -0.1], [0.4, 0.1])
        .unwrap_err()
        .contains("branch cut"));
    assert!(certify_frame_bounds([-0.75, 0.0], [-0.75, 0.0]).is_err()); // neutral multiplier
    assert!(certify_frame_bounds([0.3, 0.0], [0.3, 0.0]).is_err());
    assert!(certify_frame_bounds([-1.0, 0.0], [-1.0, 0.0]).is_ok());
    assert!(certify_frame_bounds([-0.746, 0.185], [-0.75, 0.187]).is_err());
    assert!(certify_frame_bounds([f64::NAN, 0.0], [0.0, 0.0]).is_err());
}

#[test]
fn broad_box_crossing_attracting_region_is_not_accepted_from_corner_samples() {
    // Both end regions can have valid headings; the rectangle also contains
    // the attracting cardioid and must not receive a whole-domain certificate.
    assert!(certify_frame_bounds([-1.5, -0.5], [0.1, 0.5]).is_err());
}

#[test]
fn preview_is_rust_rendered_and_uses_stable_pixel_center_coordinates() {
    let inside = MandelbrotViewport {
        min_re: -1.01,
        max_re: -0.99,
        min_im: -0.01,
        max_im: 0.01,
    };
    let outside = MandelbrotViewport {
        min_re: 1.99,
        max_re: 2.01,
        min_im: -0.01,
        max_im: 0.01,
    };
    let a = render_mandelbrot(inside, 1, 1, 64).unwrap();
    let b = render_mandelbrot(outside, 1, 1, 64).unwrap();
    assert_eq!(a.rgba, vec![9, 15, 22, 255]);
    assert_eq!(b.rgba, vec![42, 57, 70, 255]);
    let image = render_mandelbrot(inside, 32, 20, 64).unwrap();
    assert_eq!(image.rgba.len(), 32 * 20 * 4);
    assert_eq!(image.viewport, inside);
    assert_eq!(
        image.rgba,
        render_mandelbrot(inside, 32, 20, 64).unwrap().rgba
    );
}

#[test]
fn viewport_covers_neighbors_and_enforces_preview_work_limits() {
    let points = [[-0.76, 0.18], [-0.73, 0.19], [-0.72, 0.22]];
    let view = viewport_for_points(&points, 1.6).unwrap();
    for point in points {
        assert!(view.min_re < point[0] && view.max_re > point[0]);
        assert!(view.min_im < point[1] && view.max_im > point[1]);
    }
    let aspect = (view.max_re - view.min_re) / (view.max_im - view.min_im);
    assert!((aspect - 1.6).abs() < 1.0e-12);
    let single = viewport_for_points(&[[-0.75, 0.18]], 1.6).unwrap();
    assert!(single.max_im - single.min_im >= 0.01999);
    assert!(viewport_for_points(&[], 1.6).is_err());
    assert!(viewport_for_points(&points, f64::NAN).is_err());
    assert!(render_mandelbrot(view, 0, 32, 64).is_err());
    assert!(render_mandelbrot(view, 513, 32, 64).is_err());
    assert!(render_mandelbrot(view, 512, 512, 2048).is_err());
    assert!(render_mandelbrot(view, 32, 20, 4).is_err());
    assert!(
        serde_json::from_value::<MandelbrotViewport>(serde_json::json!({
            "min_re": -1, "max_re": 1, "min_im": -1, "max_im": 1, "surprise": true
        }))
        .is_err()
    );
}
