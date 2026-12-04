//! Test-only five-node bank configuration and synthetic source recipe.

#[allow(dead_code)]
#[path = "analytic_band_fixture.rs"]
pub mod band;

use runtime_core::analytic_bank::{AnalyticBankChannelConfig, AnalyticBankConfig};
use serde::Deserialize;
use std::f64::consts::TAU;

pub const RATE: u32 = 48_000;
pub const SAMPLE_COUNT: usize = 28 * RATE as usize;

#[derive(Deserialize)]
pub struct Point {
    pub source_offset: u64,
    pub phase_origin_offset: u64,
    pub re: f64,
    pub im: f64,
    pub history_ready: bool,
}

#[derive(Deserialize)]
pub struct Stage {
    pub count: usize,
    pub history_ready_count: usize,
    pub phase_valid_count: usize,
    pub first_ready_source_offset: Option<u64>,
    pub phase_origin_offset: Option<u64>,
    pub checkpoints: Vec<Point>,
}

#[derive(Deserialize)]
pub struct Channel {
    pub acoustic: Stage,
    pub modulation: Stage,
}

#[derive(Deserialize)]
pub struct Policy {
    pub name: String,
    pub acoustic_kernel: String,
    pub modulation_kernel: String,
    pub acoustic_dc_delay_seconds: f64,
    pub acoustic_group_delay_at_40_seconds: f64,
    pub modulation_dc_delay_seconds: f64,
    pub acoustic_response_at_40: [f64; 2],
    pub channels: Vec<Channel>,
}

impl Policy {
    pub fn config(&self, reference: &band::Reference) -> AnalyticBankConfig {
        fn choice(name: &str) -> band::KernelChoice {
            match name {
                "fir" => band::KernelChoice::Fir,
                "sos" => band::KernelChoice::Sos,
                _ => panic!("unknown fixture kernel {name}"),
            }
        }
        let acoustic = choice(&self.acoustic_kernel);
        let modulation = choice(&self.modulation_kernel);
        let narrow = reference.profile("48000Hz-1000Hz-100Hz");
        let broad = reference.profile("48000Hz-20000Hz-1000Hz");
        let child = reference.profile("800Hz-40Hz-10Hz");
        let mut middle = narrow.config(acoustic);
        middle.center_hz = 4000.0;
        AnalyticBankConfig {
            source_sample_rate: RATE,
            channels: vec![
                AnalyticBankChannelConfig {
                    acoustic: narrow.config(acoustic),
                    modulation: vec![child.config(modulation)],
                },
                AnalyticBankChannelConfig {
                    acoustic: middle,
                    modulation: vec![child.config(modulation)],
                },
                AnalyticBankChannelConfig {
                    acoustic: broad.config(acoustic),
                    modulation: vec![],
                },
            ],
        }
    }

    pub fn dc_delay_seconds(&self) -> f64 {
        self.acoustic_dc_delay_seconds + self.modulation_dc_delay_seconds
    }

    pub fn modulation_delay_seconds(&self) -> f64 {
        self.acoustic_group_delay_at_40_seconds + self.modulation_dc_delay_seconds
    }
}

#[derive(Deserialize)]
pub struct Reference {
    pub schema: String,
    pub coefficient_reference_sha256: String,
    pub source_sample_rate: u32,
    pub sample_count: usize,
    pub common_pre_roll_seconds: f64,
    pub policies: Vec<Policy>,
}

pub fn reference() -> Reference {
    serde_json::from_str(include_str!("../fixtures/analytic-bank-reference.json"))
        .expect("checked-in independent bank fixture must parse")
}

pub fn modulation_cycles(t: f64) -> f64 {
    if (18.0..20.0).contains(&t) {
        let u = t - 18.0;
        720.0 + 38.0 * u + u * u
    } else {
        40.0 * t
    }
}

pub fn modulation_depth(t: f64) -> f64 {
    if t < 22.0 {
        0.06
    } else {
        0.09
    }
}

/// Deliberately synthetic input. The formulas generate the fixture, never
/// infer frequencies, envelopes or filter outputs in production.
pub fn input() -> Vec<f64> {
    (0..SAMPLE_COUNT)
        .map(|n| {
            let t = n as f64 / f64::from(RATE);
            if (24.0..26.0).contains(&t) {
                return 0.0;
            }
            let cycles2 = if t < 18.0 {
                8.0 * t
            } else {
                144.0 + 40.0 * (t - 18.0)
            };
            (0.2 + modulation_depth(t) * (TAU * modulation_cycles(t)).cos())
                * (TAU * 1000.0 * t + 0.37).cos()
                + (0.2 + 0.06 * (TAU * cycles2).cos()) * (TAU * 4000.0 * t - 0.23).cos()
                + (0.15 + 0.05 * (TAU * 80.0 * t).cos()) * (TAU * 20_000.0 * t + 0.19).cos()
                + 0.03 * (TAU * 1800.0 * t + 0.11).cos()
                + 0.03 * (TAU * 4800.0 * t + 0.07).cos()
                + 0.03 * (TAU * 12_000.0 * t - 0.17).cos()
        })
        .collect()
}
