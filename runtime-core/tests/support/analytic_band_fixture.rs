//! Test/example input recipes and independent oracle data, never runtime code.

use runtime_core::analytic_band::{AnalyticBandConfig, AnalyticKernel, SosSection};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub enum KernelChoice {
    Fir,
    Sos,
}

impl KernelChoice {
    pub const ALL: [Self; 2] = [Self::Fir, Self::Sos];

    pub fn name(self) -> &'static str {
        match self {
            Self::Fir => "fir",
            Self::Sos => "sos",
        }
    }
}

#[derive(Deserialize)]
pub struct Checkpoint {
    pub offset: u64,
    pub fir: [f64; 2],
    pub sos: [f64; 2],
}

impl Checkpoint {
    pub fn value(&self, choice: KernelChoice) -> [f64; 2] {
        match choice {
            KernelChoice::Fir => self.fir,
            KernelChoice::Sos => self.sos,
        }
    }
}

#[derive(Deserialize)]
pub struct Profile {
    pub name: String,
    pub source_sample_rate: u32,
    pub center_hz: f64,
    pub nominal_half_width_hz: f64,
    pub decimation: u32,
    pub decimation_phase: u32,
    pub sample_count: usize,
    pub alias_probe_hz: f64,
    pub fir_taps: Vec<f64>,
    pub sos_sections: Vec<SosSection>,
    pub sos_warmup_samples: u32,
    pub fir_exactly_symmetric: bool,
    pub alias_probe_expected_rms: BTreeMap<String, f64>,
    pub checkpoints: Vec<Checkpoint>,
}

impl Profile {
    pub fn config(&self, choice: KernelChoice) -> AnalyticBandConfig {
        AnalyticBandConfig {
            source_sample_rate: self.source_sample_rate,
            center_hz: self.center_hz,
            decimation: self.decimation,
            decimation_phase: self.decimation_phase,
            min_magnitude: 1.0e-12,
            kernel: match choice {
                KernelChoice::Fir => AnalyticKernel::Fir {
                    taps: self.fir_taps.clone(),
                },
                KernelChoice::Sos => AnalyticKernel::Sos {
                    sections: self.sos_sections.clone(),
                    warmup_samples: self.sos_warmup_samples,
                },
            },
        }
    }

    /// This is a fixture signal recipe, not a Rust mirror of a filter.
    pub fn input(&self) -> Vec<f64> {
        let fs = f64::from(self.source_sample_rate);
        let width = self.nominal_half_width_hz;
        let duration = self.sample_count as f64 / fs;
        (0..self.sample_count)
            .map(|n| {
                if n < 17 || (self.sample_count / 3..self.sample_count / 3 + 43).contains(&n) {
                    return 0.0;
                }
                let t = n as f64 / fs;
                let chirp_cycles = 0.1 * width * t + 0.35 * width * t * t / duration;
                let envelope = 0.55 + 0.15 * (TAU * chirp_cycles).cos();
                envelope * (TAU * self.center_hz * t + 0.37).cos()
                    + 0.2 * (TAU * (self.center_hz + 0.4 * width) * t - 0.23).cos()
                    + 0.1 * (TAU * self.alias_probe_hz * t + 0.19).cos()
                    + 0.05 * (TAU * (0.33 * fs) * t).sin()
            })
            .collect()
    }

    pub fn alias_input(&self) -> Vec<f64> {
        (0..self.sample_count)
            .map(|n| {
                (TAU * self.alias_probe_hz * n as f64 / f64::from(self.source_sample_rate) + 0.2)
                    .cos()
            })
            .collect()
    }
}

#[derive(Deserialize)]
pub struct RecursiveCheckpoint {
    pub offset: u64,
    pub re: f64,
    pub im: f64,
}

#[derive(Deserialize)]
pub struct RecursiveFixture {
    pub source_sample_count: usize,
    pub acoustic_profile: String,
    pub modulation_profile: String,
    pub checkpoints: BTreeMap<String, Vec<RecursiveCheckpoint>>,
}

impl RecursiveFixture {
    pub fn input(&self) -> Vec<f64> {
        (0..self.source_sample_count)
            .map(|n| {
                0.5 * (TAU * 1000.0 * n as f64 / 48_000.0).cos()
                    + 0.5 * (TAU * 1040.0 * n as f64 / 48_000.0).cos()
            })
            .collect()
    }
}

#[derive(Deserialize)]
pub struct Reference {
    pub schema: String,
    pub numpy: String,
    pub scipy: String,
    pub profiles: Vec<Profile>,
    pub recursive: RecursiveFixture,
}

impl Reference {
    pub fn profile(&self, name: &str) -> &Profile {
        self.profiles.iter().find(|p| p.name == name).unwrap()
    }
}

pub fn reference() -> Reference {
    serde_json::from_str(include_str!("../fixtures/analytic-band-reference.json"))
        .expect("checked-in independent analytic-band fixture must parse")
}
