use num_complex::Complex64;
use runtime_core::choreography_verse2::{
    apply_verse2_delta, lobe_decomposition, lobe_position, RoutingInterpolation, RoutingKeyframe, Verse2Routing,
    Verse2RoutingTimeline,
};

#[test]
fn decomposed_requests_reconstruct_the_coupled_lobe_response() {
    let center = Complex64::new(-1., 0.);
    let headings = fixed_point_effect_headings(center).unwrap();
    let routing = Verse2Routing::default();
    for (low, high, attack) in [(0., 0., 0.), (0.4, 0.1, 0.2), (1.5, 1., 1.)] {
        let d = lobe_decomposition(center, 2, 0.105, headings, low, high, attack, routing);
        let seed = lobe_position(center, 2, 0.105, headings, low, high, attack, routing);
        assert_eq!(d.final_seed, seed);
        assert!((d.authored + d.cyan_request + d.magenta_request + d.limiter_correction - seed).norm() < 1e-14);
        if low == 0. { assert_eq!(d.cyan_request, Complex64::new(0., 0.)); }
        if high == 0. && attack == 0. { assert_eq!(d.magenta_request, Complex64::new(0., 0.)); }
    }
}
use runtime_core::model_io::fixed_point_effect_headings;

#[test]
fn silence_leaves_the_lobe_center() {
    let center = Complex64::new(-1., 0.);
    let headings = fixed_point_effect_headings(center).unwrap();
    assert_eq!(
        lobe_position(
            center,
            2,
            0.105,
            headings,
            0.,
            0.,
            0.,
            Verse2Routing::default()
        ),
        center
    );
}

#[test]
fn separately_adjustable_inputs_change_the_coupled_response() {
    let center = Complex64::new(-1., 0.);
    let headings = fixed_point_effect_headings(center).unwrap();
    let settings = Verse2Routing::default();
    let original = lobe_position(center, 2, 0.105, headings, 0.35, 0.4, 0.25, settings);
    let no_hats = lobe_position(
        center,
        2,
        0.105,
        headings,
        0.35,
        0.4,
        0.25,
        Verse2Routing {
            hihat_gain: 0.,
            ..settings
        },
    );
    let less_low = lobe_position(
        center,
        2,
        0.105,
        headings,
        0.35,
        0.4,
        0.25,
        Verse2Routing {
            low_full_scale: 1.5,
            ..settings
        },
    );
    assert!((original - no_hats).norm() > 1e-5);
    assert!((original - less_low).norm() > 1e-5);
    for seed in [original, no_hats, less_low] {
        let mut z = Complex64::new(0., 0.);
        for _ in 0..1024 {
            z = z * z + seed;
        }
        assert!(z.norm() < 2., "edited seed escaped: {seed}");
    }
}

#[test]
fn invalid_gain_settings_are_rejected() {
    let settings = Verse2Routing::default();
    assert!(settings.validate().is_ok());
    assert!(Verse2Routing {
        low_full_scale: 0.,
        ..settings
    }
    .validate()
    .is_err());
    assert!(Verse2Routing {
        high_gain: f64::NAN,
        ..settings
    }
    .validate()
    .is_err());
    assert!(Verse2Routing {
        hihat_gain: -1.,
        ..settings
    }
    .validate()
    .is_err());
}

#[test]
fn replay_preserves_reference_exactly_and_rejects_spillover() {
    let mut approved = vec![[0.25; 10]; 205];
    let baseline = vec![[0.2; 10]; 205];
    for row in &mut approved[179..204] {
        row[0] = 0.2;
        row[1] = 0.2;
    }
    assert_eq!(
        apply_verse2_delta(&approved, &baseline, &baseline, 1.).unwrap(),
        approved
    );
    let mut edited = baseline.clone();
    edited[180][0] = 0.3;
    let output = apply_verse2_delta(&approved, &baseline, &edited, 1.).unwrap();
    assert!((output[180][0] - 0.3).abs() < 1e-15);
    assert_eq!(output[179], approved[179]);
    assert_eq!(output[180][1..], approved[180][1..]);
    edited[179][4] = 0.3;
    assert!(apply_verse2_delta(&approved, &baseline, &edited, 1.).is_err());
    edited[179][4] = 0.2;
    edited[177][0] = 0.3;
    assert!(apply_verse2_delta(&approved, &baseline, &edited, 1.).is_err());
    edited[177][0] = 0.2;
    let mut mismatched = baseline.clone();
    mismatched[180][0] = 0.1;
    assert!(apply_verse2_delta(&approved, &mismatched, &edited, 1.).is_err());
}

#[test]
fn independent_automation_lanes_hold_defaults_and_interpolate() {
    let mut timeline = Verse2RoutingTimeline {
        interpolation: RoutingInterpolation::Linear,
        high_gain: vec![
            RoutingKeyframe {
                time: 180.,
                value: 0.2,
            },
            RoutingKeyframe {
                time: 200.,
                value: 0.8,
            },
        ],
        ..Verse2RoutingTimeline::default()
    };
    assert!(timeline.validate().is_ok());
    assert_eq!(timeline.at(170.).high_gain, 0.2);
    assert!((timeline.at(190.).high_gain - 0.5).abs() < 1e-15);
    assert_eq!(timeline.at(210.).high_gain, 0.8);
    assert_eq!(
        timeline.at(190.).hihat_gain,
        Verse2Routing::default().hihat_gain
    );
    timeline.low_full_scale.push(RoutingKeyframe {
        time: 180.,
        value: 0.,
    });
    assert!(timeline.validate().is_err());
    timeline.low_full_scale.clear();
    timeline.high_gain[1].time = 180.;
    assert!(timeline.validate().is_err());
}
