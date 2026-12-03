use num_complex::Complex64;
use runtime_core::choreography_verse2::{lobe_decomposition, lobe_position, Verse2Routing};
use runtime_core::model_io::fixed_point_effect_headings;

#[test]
fn requests_and_limiter_reconstruct_the_bounded_lobe_seed() {
    let target = Complex64::new(-1.0, 0.0);
    let headings = fixed_point_effect_headings(target).unwrap();
    let routing = Verse2Routing::default();
    let trace = lobe_decomposition(target, 2, 0.105, headings, 1.4, 1.2, 0.9, routing);
    let direct = lobe_position(target, 2, 0.105, headings, 1.4, 1.2, 0.9, routing);
    assert_eq!(trace.final_seed, direct);
    assert!(
        (trace.authored + trace.cyan_request + trace.magenta_request + trace.limiter_correction
            - direct)
            .norm()
            < 1e-15
    );
    assert!(trace.cyan_request.norm() > 0.0);
    assert!(trace.magenta_request.norm() > 0.0);
    assert!(trace.limiter_correction.norm() > 0.0);
}

#[test]
fn near_zero_request_has_no_artificial_limiter_correction() {
    let target = Complex64::new(-1.0, 0.0);
    let headings = fixed_point_effect_headings(target).unwrap();
    let trace = lobe_decomposition(
        target,
        2,
        0.105,
        headings,
        0.05,
        0.04,
        0.01,
        Verse2Routing::default(),
    );
    assert!(trace.limiter_correction.norm() < 1e-15);
}
