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
