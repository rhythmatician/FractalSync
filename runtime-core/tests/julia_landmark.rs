use num_complex::Complex64;
use runtime_core::julia_landmark::{Mode, Tracker, View};

#[test]
fn continuation_tracks_the_marked_root_and_publishes_atomically() {
    let mut tracker = Tracker::new().unwrap();
    let c = Complex64::new(-0.7448, 0.1131);
    let frame = tracker
        .update(c, Mode::Corrected, View::new(1080, 13500.0, 2.7).unwrap())
        .unwrap();
    assert_eq!(frame.parameter, c);
    assert!((frame.anchor * frame.anchor + frame.anchor + c + 1.0).norm() < 1e-14);
    assert!(frame.anchor.re < -0.7);
    assert!(frame.error_pixels < 1.0);
    let before = tracker.frame();
    assert!(tracker
        .update(
            Complex64::new(-0.75, 0.0),
            Mode::Corrected,
            View::new(1080, 13500.0, 2.7).unwrap()
        )
        .is_err());
    assert_eq!(tracker.frame(), before);
}

#[test]
fn all_modes_report_error_against_independent_closed_form_and_replay() {
    let view = View::new(1080, 13500.0, 2.7).unwrap();
    let mut a = Tracker::new().unwrap();
    let mut b = Tracker::new().unwrap();
    for i in 0..100 {
        let t = i as f64 * std::f64::consts::TAU / 100.0;
        let c = Complex64::new(-0.745 + 0.00049 * t.cos(), 0.113 + 0.00049 * t.sin());
        let exact =
            -(Complex64::new(1.0, 0.0) + (Complex64::new(-3.0, 0.0) - 4.0 * c).sqrt()) / 2.0;
        let mode = match i % 3 {
            0 => Mode::Held,
            1 => Mode::Predictor,
            _ => Mode::Corrected,
        };
        let frame = a.update(c, mode, view).unwrap();
        assert_eq!(frame, b.update(c, mode, view).unwrap());
        let observed = (frame.anchor - exact).norm() * 5_400_000.0;
        assert!(
            observed <= frame.error_pixels,
            "{i}: {observed} > {}",
            frame.error_pixels
        );
        if mode == Mode::Corrected {
            assert!(observed < 1.0);
        }
        assert!((frame.anchor - exact).norm() < (frame.anchor - (-1.0 - exact)).norm());
    }
}

#[test]
fn invalid_inputs_and_collision_do_not_publish_a_partial_frame() {
    let mut tracker = Tracker::new().unwrap();
    let view = View::new(1080, 13500.0, 2.7).unwrap();
    let before = tracker.frame();
    for c in [
        Complex64::new(f64::NAN, 0.0),
        Complex64::new(-0.75, 0.0),
        Complex64::new(-0.74449, 0.113),
    ] {
        assert!(tracker.update(c, Mode::Corrected, view).is_err());
        assert_eq!(tracker.frame(), before);
    }
    assert!(View::new(0, 1.0, 2.7).is_none());
    assert!(View::new(1080, f64::INFINITY, 2.7).is_none());
    assert!(View::new(1080, 1.0, 0.0).is_none());
}

#[test]
fn synchronous_reference_and_external_localization_consume_pixel_budget() {
    use runtime_core::julia_landmark::Confidence;
    let view = View::with_localization_error(1080, 13500.0, 2.7, 1e-8).unwrap();
    let mut tracker = Tracker::new().unwrap();
    let c = Complex64::new(-0.7447, 0.1132);
    let frame = tracker.update(c, Mode::Synchronous, view).unwrap();
    assert_eq!(frame.confidence, Confidence::NumericalEstimate);
    assert!(frame.error_pixels >= 0.054);
    assert!(frame.error_pixels < 1.0);
    assert!(frame.residual < 1e-14);
    assert!(View::with_localization_error(1080, 13500.0, 2.7, -1.0).is_none());
    assert!(View::with_localization_error(1080, 13500.0, 2.7, f64::NAN).is_none());
}

#[test]
fn cardinal_samples_near_certificate_boundary_match_high_precision_reference() {
    // Fixtures independently evaluated with 45-decimal fixed-point integer Newton arithmetic.
    let cases = [
        (
            (-0.74451, 0.113),
            (-0.7319949187687236, 0.24353981673333552),
        ),
        ((-0.74549, 0.113), (-0.7330021079624981, 0.2424870765937179)),
        ((-0.745, 0.11349), (-0.7330236988680288, 0.2435160040616175)),
        (
            (-0.745, 0.11251),
            (-0.7319709533912512, 0.24250881059715335),
        ),
    ];
    let view = View::new(1080, 13500.0, 2.7).unwrap();
    for ((cr, ci), (pr, pi)) in cases {
        let mut tracker = Tracker::new().unwrap();
        let c = Complex64::new(cr, ci);
        let expected = Complex64::new(pr, pi);
        for mode in [
            Mode::Held,
            Mode::Predictor,
            Mode::Synchronous,
            Mode::Corrected,
        ] {
            let frame = tracker.update(c, mode, view).unwrap();
            let pixel_error = (frame.anchor - expected).norm() * 5_400_000.0;
            assert!(pixel_error <= frame.error_pixels);
            if matches!(mode, Mode::Synchronous | Mode::Corrected) {
                assert!(pixel_error < 1.0);
            }
        }
    }
}

#[test]
fn budget_accounts_for_stale_parameter_even_if_refresh_is_fast() {
    let view = View::new(1080, 13500.0, 2.7).unwrap();
    let mut tracker = Tracker::new().unwrap();
    let c = Complex64::new(-0.744999, 0.113);
    let first = tracker.update(c, Mode::Held, view).unwrap();
    let repeated = tracker.update(c, Mode::Held, view).unwrap();
    assert_eq!(first, repeated);
    assert!(first.error_pixels > 1.0);
    let predicted = tracker.update(c, Mode::Predictor, view).unwrap();
    assert!(predicted.error_pixels < 1.0);
}

#[test]
fn pixel_error_budget_never_underflows_to_zero() {
    assert!(View::new(1, f64::MIN_POSITIVE, f64::MAX).is_none());
    let view = View::new(1, f64::MIN_POSITIVE, 1.0).unwrap();
    let mut tracker = Tracker::new().unwrap();
    let frame = tracker
        .update(Complex64::new(-0.745, 0.113), Mode::Corrected, view)
        .unwrap();
    assert!(frame.error_pixels > 0.0);
}

#[test]
fn initial_frame_does_not_claim_a_zero_pixel_error_without_a_view() {
    assert!(Tracker::new().unwrap().frame().error_pixels.is_infinite());
}
