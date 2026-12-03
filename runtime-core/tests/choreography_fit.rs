use runtime_core::choreography_fit::{fit_smooth_nodes, sample_smooth_nodes};

#[test]
fn adaptive_nodes_stay_within_tolerance_and_keep_explicit_anchors() {
    let samples: Vec<f64> = (0..121)
        .map(|i| {
            let t = i as f64 / 120.0;
            0.4 + 0.3 * t * t * (3.0 - 2.0 * t)
        })
        .collect();
    let fit = fit_smooth_nodes(&samples, &[30, 90], 0.001).unwrap();
    assert!(fit.nodes.len() < samples.len());
    for i in [0, 30, 90, 120] {
        assert!(fit.nodes.iter().any(|key| key.index == i));
    }
    for (i, expected) in samples.iter().enumerate() {
        assert!(
            (sample_smooth_nodes(&fit.nodes, i as f64).unwrap() - expected).abs() <= 0.001 + 1e-12
        );
    }
}

#[test]
fn holds_and_abrupt_cuts_can_keep_both_endpoints() {
    let mut samples = vec![0.3; 21];
    samples.extend(vec![0.8; 21]);
    let fit = fit_smooth_nodes(&samples, &[20, 21], 0.0001).unwrap();
    for i in [0, 20, 21, 41] {
        assert!(fit.nodes.iter().any(|key| key.index == i));
    }
    assert_eq!(sample_smooth_nodes(&fit.nodes, 20.).unwrap(), 0.3);
    assert_eq!(sample_smooth_nodes(&fit.nodes, 21.).unwrap(), 0.8);
    assert_eq!(sample_smooth_nodes(&fit.nodes, 10.).unwrap(), 0.3);
    assert_eq!(sample_smooth_nodes(&fit.nodes, 32.).unwrap(), 0.8);
}

#[test]
fn invalid_inputs_fail_closed() {
    assert!(fit_smooth_nodes(&[], &[], 0.001).is_err());
    assert!(fit_smooth_nodes(&[0.0, f64::NAN], &[], 0.001).is_err());
    assert!(fit_smooth_nodes(&[0.0, 1.0], &[2], 0.001).is_err());
    assert!(fit_smooth_nodes(&[0.0, 1.0], &[], -0.1).is_err());
}
