//! Native, opt-in demonstration of aliasing created by squared-envelope sampling.
//! Optional first argument writes the report to that path; otherwise prints it.

#[allow(dead_code)]
#[path = "../tests/support/analytic_bank_alias_fixture.rs"]
mod fixture;

use runtime_core::analytic_band::ANALYTIC_BAND_VERSION;
use runtime_core::analytic_bank::ANALYTIC_BANK_VERSION;
use serde_json::json;
use sha2::{Digest, Sha256};

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cases = fixture::evaluate()?;
    let coefficients = include_bytes!("../tests/fixtures/analytic-band-reference.json");
    let report = json!({
        "schema": "analytic-bank-nonlinear-alias/1",
        "analytic_band_version": ANALYTIC_BAND_VERSION,
        "analytic_bank_version": ANALYTIC_BANK_VERSION,
        "coefficient_reference_sha256": sha256(coefficients),
        "source_sha256": {
            "runtime-core/src/analytic_band.rs": sha256(include_bytes!("../src/analytic_band.rs")),
            "runtime-core/src/analytic_bank.rs": sha256(include_bytes!("../src/analytic_bank.rs")),
            "runtime-core/tests/support/analytic_band_fixture.rs": sha256(include_bytes!("../tests/support/analytic_band_fixture.rs")),
            "runtime-core/tests/support/analytic_bank_alias_fixture.rs": sha256(include_bytes!("../tests/support/analytic_bank_alias_fixture.rs")),
            "runtime-core/examples/analytic_bank_alias_probe.rs": sha256(include_bytes!("analytic_bank_alias_probe.rs")),
            "Cargo.lock": sha256(include_bytes!("../../Cargo.lock"))
        },
        "acoustic_coefficient_profile": fixture::ACOUSTIC_PROFILE,
        "child_coefficient_profile": fixture::CHILD_PROFILE,
        "source_sample_rate_hz": fixture::ROOT_RATE,
        "input_tones": [
            {"frequency_hz": fixture::LOWER_HZ, "amplitude": fixture::TONE_AMPLITUDE, "phase_radians": fixture::LOWER_PHASE},
            {"frequency_hz": fixture::UPPER_HZ, "amplitude": fixture::TONE_AMPLITUDE, "phase_radians": fixture::UPPER_PHASE}
        ],
        "pre_roll_seconds": fixture::PRE_ROLL_SECONDS,
        "score_interval_seconds": [fixture::PRE_ROLL_SECONDS, fixture::PRE_ROLL_SECONDS + fixture::SCORE_SECONDS],
        "chunk_samples": 128,
        "parent_and_child_decimation_phase": 0,
        "complex_parent_coefficient_convention": "mean(z * exp(-i*2*pi*f*t)); t is root availability time",
        "real_power_coefficient_convention": "2*mean(power * exp(-i*2*pi*f*t)); cosine amplitude is the complex coefficient magnitude",
        "positive_branch_oracle": "a_low=0.5*H(-80)*exp(i*0.37), a_high=0.5*H(80)*exp(-i*0.23); DC=|a_low|^2+|a_high|^2; C160=2*a_high*conj(a_low). Small real-input negative images are measured but excluded from this oracle.",
        "alias_phase_convention": "Parent grid starts at root index zero. At 200 Hz, +160 folds to -40; the positive 40 Hz power coefficient is conj(C160). They are one sampled component, not two independent estimates.",
        "child_phase_convention": "Remove only exp(i*2*pi*child_center*child_phase_origin/root_rate) from measured output. No acoustic transfer-phase, gain or delay compensation.",
        "child_rate_scaling": "The same preserved digital lowpass coefficients and warmup sample counts are used at both parent rates. At 200 Hz their physical pass/stop edges are 2.5/3.75 Hz; at 800 Hz they are 10/15 Hz. Both 40 Hz children measure an on-center component. This is not a matched-bandwidth comparison.",
        "diagnostic_gates": {
            "parent_branch_max_absolute_complex_error": 0.0003,
            "desired_component_max_relative_complex_error": 0.002,
            "desired_component_max_phase_error_radians": 0.002,
            "protected_parent_40hz_max_coherent_energy_ratio": 1e-12,
            "protected_parent_40hz_child_max_relative_rms_db": -65,
            "scope": "Scientific regression tolerances for this declared fixture, not arbitrary-input or perceptual bounds. The 200 Hz case must reproduce the false 40 Hz component."
        },
        "scope": "Controlled stationary native experiment, not a runtime safety policy or a perceptual result. The test tones are linearly Nyquist-safe at both parent rates; the full declared acoustic stopband is not linearly protected at 200 Hz. Finite filter leakage and child DC/image leakage remain in the measurements. No 160 Hz child is constructed at a 200 Hz source rate.",
        "cases": cases,
    });
    let mut bytes = serde_json::to_vec_pretty(&report)?;
    bytes.push(b'\n');
    if let Some(path) = std::env::args().nth(1) {
        std::fs::write(path, bytes)?;
    } else {
        use std::io::Write;
        std::io::stdout().write_all(&bytes)?;
    }
    Ok(())
}
