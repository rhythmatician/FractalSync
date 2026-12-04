#![cfg(feature = "experimental-analytic-band")]

use runtime_core::auditory_layout::{
    erb_rate_to_hz, hz_to_erb_rate, nominal_erb_width_hz, AuditoryLayoutError, ErbLayoutConfig,
    MAX_ERB_CHANNELS,
};

fn config() -> ErbLayoutConfig {
    ErbLayoutConfig {
        source_sample_rate: 48_000,
        min_center_hz: 20.0,
        max_center_hz: 20_000.0,
        step_erb: 1.0,
        max_channels: 128,
    }
}

#[test]
fn conventional_reference_values_and_inverse_round_trip() {
    assert_eq!(nominal_erb_width_hz(0.0).unwrap(), 24.7);
    assert_eq!(hz_to_erb_rate(0.0).unwrap(), 0.0);
    assert_eq!(erb_rate_to_hz(0.0).unwrap(), 0.0);
    // Independent decimal evaluations of the published rounded expressions.
    assert!((nominal_erb_width_hz(1000.0).unwrap() - 132.639).abs() < 1e-12);
    assert!((hz_to_erb_rate(1000.0).unwrap() - 15.621449713970488).abs() < 1e-13);
    assert!((hz_to_erb_rate(20000.0).unwrap() - 41.65407847127976).abs() < 1e-13);
    for frequency in [1e-10, 0.01, 20.0, 100.0, 1000.0, 8000.0, 23999.0] {
        let recovered = erb_rate_to_hz(hz_to_erb_rate(frequency).unwrap()).unwrap();
        assert!((recovered / frequency - 1.0).abs() < 2e-14);
    }
}

#[test]
fn index_grid_is_repeatable_and_uniform_in_erb_rate_but_not_hz() {
    let cfg = config();
    let bands = cfg.bands().unwrap();
    assert_eq!(bands, cfg.bands().unwrap());
    // floor(E(20000) - E(20)) + 1 = 41; no extra off-grid endpoint.
    assert_eq!(bands.len(), 41);
    assert_eq!(bands[0].center_hz, 20.0);
    assert!((bands.last().unwrap().center_hz - 18181.717358049555).abs() < 1e-9);
    let first_rate = bands[0].erb_rate;
    let mut previous_gap_hz = 0.0;
    for (index, band) in bands.iter().enumerate() {
        assert_eq!(band.erb_rate, first_rate + index as f64);
        assert!(band.center_hz >= cfg.min_center_hz && band.center_hz <= cfg.max_center_hz);
        assert!(band.nominal_erb_hz.is_finite() && band.nominal_erb_hz > 0.0);
        assert!((hz_to_erb_rate(band.center_hz).unwrap() - band.erb_rate).abs() < 2e-14);
        if index > 0 {
            let gap_hz = band.center_hz - bands[index - 1].center_hz;
            assert!(gap_hz > previous_gap_hz);
            previous_gap_hz = gap_hz;
        }
    }
}

#[test]
fn density_is_explicit_and_singleton_does_not_invent_an_endpoint() {
    let mut cfg = config();
    cfg.step_erb = 0.5;
    assert_eq!(cfg.bands().unwrap().len(), 82);
    cfg.step_erb = 100.0;
    let bands = cfg.bands().unwrap();
    assert_eq!(bands.len(), 1);
    assert_eq!(bands[0].center_hz, cfg.min_center_hz);
    cfg.max_center_hz = cfg.min_center_hz;
    cfg.step_erb = f64::MIN_POSITIVE;
    cfg.max_channels = 1;
    assert_eq!(cfg.bands().unwrap().len(), 1);
}

#[test]
fn channel_budget_fails_without_truncating_or_allocating_unboundedly() {
    let mut cfg = config();
    cfg.max_channels = 40;
    assert_eq!(
        cfg.bands(),
        Err(AuditoryLayoutError::ChannelLimitExceeded { limit: 40 })
    );
    cfg.max_channels = 41;
    assert_eq!(cfg.bands().unwrap().len(), 41);
    cfg.step_erb = 1e-6;
    cfg.max_channels = MAX_ERB_CHANNELS;
    assert_eq!(
        cfg.bands(),
        Err(AuditoryLayoutError::ChannelLimitExceeded {
            limit: MAX_ERB_CHANNELS
        })
    );
    for budget in [0, MAX_ERB_CHANNELS + 1, usize::MAX] {
        cfg.max_channels = budget;
        assert!(matches!(
            cfg.bands(),
            Err(AuditoryLayoutError::InvalidConfig(_))
        ));
    }
}

#[test]
fn malformed_bounds_rates_and_density_are_rejected() {
    let base = config();
    let mut invalid = Vec::new();
    invalid.push(ErbLayoutConfig {
        source_sample_rate: 0,
        ..base.clone()
    });
    invalid.push(ErbLayoutConfig {
        min_center_hz: 20_001.0,
        ..base.clone()
    });
    invalid.push(ErbLayoutConfig {
        max_center_hz: 24_000.0,
        ..base.clone()
    });
    invalid.push(ErbLayoutConfig {
        max_center_hz: 48_000.0,
        ..base.clone()
    });
    for value in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        invalid.push(ErbLayoutConfig {
            min_center_hz: value,
            ..base.clone()
        });
        invalid.push(ErbLayoutConfig {
            max_center_hz: value,
            ..base.clone()
        });
        invalid.push(ErbLayoutConfig {
            step_erb: value,
            ..base.clone()
        });
    }
    invalid.push(ErbLayoutConfig {
        step_erb: 0.0,
        ..base
    });
    for cfg in invalid {
        assert!(
            matches!(cfg.bands(), Err(AuditoryLayoutError::InvalidConfig(_))),
            "{cfg:?}"
        );
    }
}

#[test]
fn conversion_rejects_nonphysical_values_and_unrepresentable_grids() {
    for value in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(hz_to_erb_rate(value).is_err());
        assert!(erb_rate_to_hz(value).is_err());
        assert!(nominal_erb_width_hz(value).is_err());
    }
    assert!(erb_rate_to_hz(f64::MAX).is_err());
    assert_eq!(
        ErbLayoutConfig {
            step_erb: f64::MIN_POSITIVE,
            ..config()
        }
        .bands(),
        Err(AuditoryLayoutError::UnrepresentableSpacing)
    );
}

#[test]
fn layout_does_not_claim_its_nominal_width_is_a_real_kernel_or_nyquist_guard() {
    let cfg = ErbLayoutConfig {
        source_sample_rate: 48_000,
        min_center_hz: 23_999.0,
        max_center_hz: 23_999.0,
        step_erb: 1.0,
        max_channels: 1,
    };
    let band = cfg.bands().unwrap()[0];
    // Only the center is below Nyquist. Filter design still has to decide
    // whether this nominal width is appropriate, realizable and alias-safe.
    assert!(band.center_hz + band.nominal_erb_hz / 2.0 > 24_000.0);
}

#[test]
fn explicit_configuration_round_trips_and_rejects_unknown_parameters() {
    let cfg = config();
    let json = serde_json::to_string(&cfg).unwrap();
    assert_eq!(serde_json::from_str::<ErbLayoutConfig>(&json).unwrap(), cfg);
    let mut unknown = serde_json::to_value(&cfg).unwrap();
    unknown["automatic_decimation"] = serde_json::json!(true);
    assert!(serde_json::from_value::<ErbLayoutConfig>(unknown).is_err());
}
