use num_complex::Complex64 as C;
use runtime_core::choreography_solo1::solo_seed_decomposition;

#[test]
fn native_radial_and_cyan_magenta_terms_reconstruct_seed() {
    let anchor = C::new(-0.74, 0.12);
    let cyan = C::new(0.6, 0.8);
    let magenta = C::new(-0.8, 0.6);
    let parts = solo_seed_decomposition(anchor, 1.23, 0.7, 0.8, cyan, magenta);
    let sum = parts.authored + parts.low_radial + parts.cyan + parts.magenta;
    assert!((sum - parts.final_seed).norm() < 1e-15);
    assert!(parts.low_radial.norm() > 0.0);
    assert!((parts.cyan - cyan * (0.0014 * 0.7)).norm() < 1e-15);
    assert!((parts.magenta - magenta * (0.005 * 0.8)).norm() < 1e-15);
}

#[test]
fn silent_inputs_leave_the_authored_orbit() {
    let parts = solo_seed_decomposition(
        C::new(-0.74, 0.12),
        1.,
        0.,
        0.,
        C::new(1., 0.),
        C::new(0., 1.),
    );
    assert_eq!(parts.final_seed, parts.authored);
    assert_eq!(parts.low_radial, C::new(0., 0.));
    assert_eq!(parts.cyan, C::new(0., 0.));
    assert_eq!(parts.magenta, C::new(0., 0.));
}
