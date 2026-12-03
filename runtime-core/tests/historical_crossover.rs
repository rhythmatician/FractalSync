#[allow(dead_code)]
#[path = "../src/historical_crossover.rs"]
mod historical_crossover;
use historical_crossover::{CrossoverTargets, HistoricalCrossover, HistoricalCrossoverConfig};

#[test]
fn fixed_default_bandpasses_match_scipy_butterworth_impulse_response() {
    // scipy.signal.sosfilt(butter(3, [lo, hi], fs=48000,
    // btype="bandpass", output="sos"), impulse)
    let expected = [
        [
            9.652914516226407e-7,
            5.75308857829694e-6,
            1.7105158077899887e-5,
            3.571884002359529e-5,
            0.0001767976579359399,
            0.0007196466891011068,
            0.0023981122183612804,
            0.0055142697756449515,
            0.003325893372713842,
        ],
        [
            0.0006722132844901952,
            0.003774372073030312,
            0.010331346194620243,
            0.019420770195180886,
            0.05476957542078987,
            0.031530624411984676,
            -0.04189275464285573,
            -0.0064717927502367,
            0.005840809076985098,
        ],
        [
            0.01207428791092232,
            0.05490594177456111,
            0.10560591360600555,
            0.10721439111728409,
            -0.19547349689962357,
            0.06549555537176008,
            -0.019211542153210436,
            -0.0019737468272208415,
            3.0958787970812876e-6,
        ],
    ];
    let mut filter = HistoricalCrossover::new(HistoricalCrossoverConfig::default()).unwrap();
    let checkpoints = [0, 1, 2, 3, 7, 15, 31, 63, 127];
    for i in 0..128 {
        let v = filter
            .process_sample(
                if i == 0 { 1.0 } else { 0.0 },
                CrossoverTargets {
                    low_hz: 180.0,
                    high_hz: 1600.0,
                },
            )
            .unwrap();
        if let Some(k) = checkpoints.iter().position(|x| *x == i) {
            for band in 0..3 {
                assert!(
                    (v.samples[band] - expected[band][k]).abs() < 1e-10,
                    "frame {i} band {band}: {} vs {}",
                    v.samples[band],
                    expected[band][k]
                );
            }
        }
    }
}

#[test]
fn changing_cutoffs_changes_real_audio_band_energy_and_keeps_state_finite() {
    let mut fixed = HistoricalCrossover::new(HistoricalCrossoverConfig::default()).unwrap();
    let mut shifted = HistoricalCrossover::new(HistoricalCrossoverConfig::default()).unwrap();
    let mut a = 0.0;
    let mut b = 0.0;
    for i in 0..24000 {
        let signal = (2.0 * std::f64::consts::PI * 400.0 * i as f64 / 48000.0).sin();
        let original = fixed
            .process_sample(
                signal,
                CrossoverTargets {
                    low_hz: 180.0,
                    high_hz: 1600.0,
                },
            )
            .unwrap();
        let target = if i < 12000 {
            CrossoverTargets {
                low_hz: 180.0,
                high_hz: 1600.0,
            }
        } else {
            CrossoverTargets {
                low_hz: 800.0,
                high_hz: 1600.0,
            }
        };
        let modified = shifted.process_sample(signal, target).unwrap();
        assert!(modified.rms.iter().all(|v| v.is_finite()));
        if i > 22000 {
            a += original.rms[0];
            b += modified.rms[0];
        }
    }
    assert!(
        b > a * 3.0,
        "low band must respond to moving the crossover: {a} vs {b}"
    );
}

#[test]
fn invalid_cutoffs_are_rejected_before_state_changes() {
    let mut a = HistoricalCrossover::new(HistoricalCrossoverConfig::default()).unwrap();
    let mut b = a.clone();
    assert!(a
        .process_sample(
            1.0,
            CrossoverTargets {
                low_hz: 1700.0,
                high_hz: 1600.0
            }
        )
        .is_err());
    let target = CrossoverTargets {
        low_hz: 180.0,
        high_hz: 1600.0,
    };
    assert_eq!(
        a.process_sample(1.0, target).unwrap().samples,
        b.process_sample(1.0, target).unwrap().samples
    );
}

#[test]
fn fixed_default_rms_matches_historical_scipy_on_multitone_audio() {
    let expected = [
        [
            0.0,
            0.11350964691818456,
            0.2145954607184521,
            0.21193849546095622,
            0.21200526969304287,
            0.21200527085947038,
            0.21200528067347826,
        ],
        [
            0.0,
            0.086634245977099,
            0.1441399735539471,
            0.14406233218176578,
            0.14406233218176812,
            0.14406233218176792,
            0.1440730341483408,
        ],
        [
            0.0,
            0.04349501070639113,
            0.07187828626551983,
            0.07187828623409041,
            0.071878286234091,
            0.07187828623409058,
            0.07187446823648798,
        ],
    ];
    let checkpoints = [0, 800, 2400, 4800, 12000, 24000, 47999];
    let mut filter = HistoricalCrossover::new(HistoricalCrossoverConfig::default()).unwrap();
    let target = CrossoverTargets {
        low_hz: 180.0,
        high_hz: 1600.0,
    };
    for i in 0..48000 {
        if let Some(k) = checkpoints.iter().position(|x| *x == i) {
            let rms = filter.current_rms();
            for band in 0..3 {
                assert!(
                    (rms[band] - expected[band][k]).abs() < 1e-9,
                    "sample {i}, band {band}: {} vs {}",
                    rms[band],
                    expected[band][k]
                );
            }
        }
        let time = i as f64 / 48000.0;
        let signal = 0.3 * (2.0 * std::f64::consts::PI * 100.0 * time).sin()
            + 0.2 * (2.0 * std::f64::consts::PI * 900.0 * time).sin()
            + 0.1 * (2.0 * std::f64::consts::PI * 3000.0 * time).sin();
        filter.process_sample(signal, target).unwrap();
    }
}

#[test]
fn percentile_normalization_matches_the_fixed_historical_rule() {
    use historical_crossover::{historical_normalizers, normalize_historical};
    let data: Vec<[f64; 3]> = (0..101).map(|i| [i as f64, 2.0 * i as f64, 0.0]).collect();
    let scale = historical_normalizers(&data).unwrap();
    assert_eq!(scale, [96.0, 192.0, 1e-8]);
    assert_eq!(
        normalize_historical([192.0, 192.0, 0.0], scale).unwrap(),
        [1.5, 1.0, 0.0]
    );
}

#[test]
fn pole_pair_reconfiguration_during_automation_does_not_blow_up() {
    let mut f = HistoricalCrossover::new(HistoricalCrossoverConfig::default()).unwrap();
    let mut prev = [0.0_f64; 3];
    let mut max_step = 0.0_f64;
    for i in 0..48000 * 4 {
        let phase = (i / 12000) % 2;
        let target = if phase == 0 {
            CrossoverTargets {
                low_hz: 130.0,
                high_hz: 1500.0,
            }
        } else {
            CrossoverTargets {
                low_hz: 500.0,
                high_hz: 2800.0,
            }
        };
        let time = i as f64 / 48000.0;
        let sample = 0.3 * (2.0 * std::f64::consts::PI * 110.0 * time).sin()
            + 0.3 * (2.0 * std::f64::consts::PI * 1200.0 * time).sin();
        let out = f.process_sample(sample, target).unwrap();
        for band in 0..3 {
            max_step = max_step.max((out.samples[band] - prev[band]).abs());
        }
        prev = out.samples;
        assert!(
            out.samples.iter().all(|x| x.abs() < 3.0),
            "unstable audio at sample {i}: {:?}",
            out.samples
        );
    }
    println!("max step {max_step}");
}
