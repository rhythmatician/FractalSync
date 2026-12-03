use num_complex::Complex64 as C;
use runtime_core::choreography_verse2::{lobe_decomposition, Verse2Routing};
use runtime_core::choreography_verse2_relocate::relocate_lobe_hold;
use runtime_core::model_io::fixed_point_effect_headings;

#[test]
fn unchanged_hold_preserves_original_and_moved_hold_recomputes_locally() {
    let original = C::new(-1., 0.);
    let edited = C::new(-1., 0.01);
    let headings = fixed_point_effect_headings(original).unwrap();
    let routing = Verse2Routing::default();
    let before = lobe_decomposition(original, 2, 0.105, headings, 0.4, 0.2, 0.1, routing);
    let unchanged = relocate_lobe_hold(original, original, 2, 0.105, headings, 0.4, 0.2, 0.1, routing).unwrap();
    assert_eq!(unchanged.final_seed, before.final_seed);
    let moved = relocate_lobe_hold(original, edited, 2, 0.105, headings, 0.4, 0.2, 0.1, routing).unwrap();
    let expected = lobe_decomposition(edited, 2, 0.105, fixed_point_effect_headings(edited).unwrap(), 0.4, 0.2, 0.1, routing);
    assert_eq!(moved.final_seed, expected.final_seed);
    assert!((moved.cyan_request - before.cyan_request).norm() > 1e-6);
    assert!((moved.authored + moved.cyan_request + moved.magenta_request + moved.limiter_correction - moved.final_seed).norm() < 1e-14);
}

#[test]
fn rejects_cross_lobe_and_invalid_edits() {
    let original = C::new(-1., 0.);
    let headings = fixed_point_effect_headings(original).unwrap();
    let routing = Verse2Routing::default();
    assert!(relocate_lobe_hold(original, C::new(0., 0.), 2, 0.105, headings, 0.4, 0.2, 0.1, routing).is_err());
    assert!(relocate_lobe_hold(original, C::new(f64::NAN, 0.), 2, 0.105, headings, 0.4, 0.2, 0.1, routing).is_err());
}
