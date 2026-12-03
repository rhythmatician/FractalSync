use num_complex::Complex64;
use runtime_core::distance_field::{
    global_test_mutex, load_builtin_distance_field, sample_signed_distance_field,
    sample_signed_distance_field_f64, set_distance_field_from_vec,
};
use runtime_core::geometry_provider::{
    query_authoring_geometry, query_bridge_geometry, AUTHORING_GEOMETRY_PROVIDER_VERSION,
    GEOMETRY_PROVIDER_VERSION,
};

#[test]
fn authoring_interpolation_retains_sub_float32_motion_without_changing_legacy_output() {
    let _guard = global_test_mutex().lock().unwrap();
    // Exact binary coefficients for D(x,y)=1+x; its derivative is known.
    let data = (0..17)
        .flat_map(|_| (0..17).map(|x| x as f32 / 8.0))
        .collect();
    set_distance_field_from_vec(data, 17, 17, -1.0, 1.0, -1.0, 1.0).unwrap();
    let points = [
        Complex64::new(0.125, 0.125),
        Complex64::new(0.125 + 1e-8, 0.125),
    ];
    let legacy = sample_signed_distance_field(&points).unwrap();
    let precise = sample_signed_distance_field_f64(&points).unwrap();
    assert_eq!(
        legacy,
        [1.125f32, 1.125f32],
        "legacy output keeps its f32 quantization"
    );
    assert!((precise[1] - precise[0] - 1e-8).abs() < 1e-14);
    let jet = query_authoring_geometry(points[1], 1e-4).unwrap();
    assert_eq!(jet.provider_version, AUTHORING_GEOMETRY_PROVIDER_VERSION);
    assert!((jet.grad_d[0] - 1.0).abs() < 1e-11);
    assert!(jet.grad_d[1].abs() < 1e-11);
    assert!(jet.hessian_d.iter().flatten().all(|x| x.abs() < 1e-10));
    let old = query_bridge_geometry(points[1], 1e-4).unwrap();
    assert_eq!(old.provider_version, GEOMETRY_PROVIDER_VERSION);
    assert_eq!(old.d, legacy[1] as f64);
    assert_eq!(
        old.resolved_scale, jet.resolved_scale,
        "precision does not invent raster resolution"
    );
    load_builtin_distance_field("mandelbrot_default").unwrap();
}

#[test]
fn precise_small_raster_uses_bilinear_interpolation_and_same_outside_extension() {
    let _guard = global_test_mutex().lock().unwrap();
    set_distance_field_from_vec(vec![1.0, 2.0, 3.0, 4.0], 2, 2, 0.0, 1.0, 0.0, 1.0).unwrap();
    let points = [Complex64::new(0.25, 0.5), Complex64::new(2.0, 0.5)];
    assert_eq!(
        sample_signed_distance_field_f64(&points).unwrap(),
        vec![2.25, 4.0]
    );
    assert_eq!(
        sample_signed_distance_field(&points).unwrap(),
        vec![2.25, 4.0]
    );
    load_builtin_distance_field("mandelbrot_default").unwrap();
}
