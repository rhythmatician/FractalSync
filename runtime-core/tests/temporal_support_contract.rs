//! Independent input-model contracts for finite temporal support. Candidate
//! phases are supplied explicitly; these tests do not claim CycleBank detects
//! the generated components. Native PCM characterization covers that seam.

use runtime_core::cycle_bank::{CycleBankConfig, CycleMode};
use runtime_core::temporal_support::{
    temporal_support_recipe, TemporalSupport, TemporalSupportDiagnostic, TemporalSupportStatus,
    TEMPORAL_SUPPORT_MAX_HISTORY,
};
use runtime_core::timebase::{CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};
use std::f64::consts::{PI, TAU};

const DT: f64 = CANONICAL_HOP_LENGTH as f64 / CANONICAL_SAMPLE_RATE as f64;
const HOP: u64 = CANONICAL_HOP_LENGTH as u64;

fn mode(id: u64, frequency_hz: f64, phase: f64) -> CycleMode {
    CycleMode {
        id,
        frequency_hz,
        phase: (phase + PI).rem_euclid(TAU) - PI,
        strength: 0.1,
        confidence: 1.0,
        channel_support: 1.0,
        age: 1000,
        missing_observations: 0,
        frequency_slope: 0.0,
        frequency_uncertainty: 0.0,
    }
}

fn observed(id: u64, hz: f64, tick: usize) -> CycleMode {
    mode(id, hz, TAU * hz * tick as f64 * DT)
}

fn default_support() -> TemporalSupport {
    TemporalSupport::new(&CycleBankConfig::default()).unwrap()
}

fn find(diagnostics: &[TemporalSupportDiagnostic], id: u64) -> &TemporalSupportDiagnostic {
    diagnostics
        .iter()
        .find(|entry| entry.mode_id == id)
        .unwrap()
}

#[test]
fn weak_same_channel_components_survive_after_conditioning_on_the_stronger_one() {
    for ratio in [0.1, 0.01] {
        let mut support = default_support();
        let mut diagnostics = Vec::new();
        for tick in 1..=300 {
            let a = observed(1, 2.0, tick);
            let b = observed(2, 2.7, tick);
            let input = 0.2 + 0.1 * a.phase.cos() + 0.1 * ratio * b.phase.cos();
            diagnostics = support
                .observe(tick as u64 * HOP, &[input], &[a, b])
                .unwrap();
        }
        for (id, expected) in [(1, 0.1), (2, 0.1 * ratio)] {
            let diagnostic = find(&diagnostics, id);
            assert!(
                diagnostic.is_supported(),
                "ratio {ratio}, id {id}: {diagnostic:?}"
            );
            assert!((diagnostic.channels[0].amplitude - expected).abs() < 1e-10);
            assert!((diagnostic.channels[0].partial_r_squared - 1.0).abs() < 1e-10);
        }
    }
}

#[test]
fn a_new_frequency_cannot_supply_the_retained_old_candidate_with_support() {
    let mut support = default_support();
    let mut diagnostics = Vec::new();
    for tick in 1..=400 {
        let old = observed(1, 2.0, tick);
        let new = observed(2, 2.7, tick);
        // Both candidate clocks remain present, with identical reported
        // strength/confidence. Only the measured input changes at four seconds.
        let phase = if tick as f64 * DT < 4.0 {
            old.phase
        } else {
            new.phase
        };
        diagnostics = support
            .observe(tick as u64 * HOP, &[0.2 + 0.1 * phase.cos()], &[old, new])
            .unwrap();
    }
    let old = find(&diagnostics, 1);
    let new = find(&diagnostics, 2);
    assert_eq!(old.status, TemporalSupportStatus::BelowEvidenceThreshold);
    assert!(old.channels[0].amplitude < 1e-10);
    assert!(new.is_supported());
    assert!((new.channels[0].amplitude - 0.1).abs() < 1e-10);
}

#[test]
fn zero_constant_and_tiny_coherent_inputs_are_not_fresh_measurable_components() {
    for (dc, amplitude) in [(0.0, 0.0), (0.2, 0.0), (0.2, 1e-12)] {
        let mut support = default_support();
        let mut last = Vec::new();
        for tick in 1..=200 {
            let candidate = observed(1, 2.0, tick);
            let input = dc + amplitude * candidate.phase.cos();
            last = support
                .observe(tick as u64 * HOP, &[input], &[candidate])
                .unwrap();
        }
        let diagnostic = &last[0];
        assert_eq!(
            diagnostic.status,
            TemporalSupportStatus::BelowEvidenceThreshold
        );
        assert!(diagnostic.channels[0].amplitude < 2e-4);
        if amplitude > 0.0 {
            // High normalized coherence is not a substitute for declared
            // absolute measurement resolution, even at confidence=1.
            assert!(diagnostic.channels[0].partial_r_squared > 0.99);
        }
    }
}

#[test]
fn a_cleared_window_rejects_zero_input_while_the_old_clock_continues() {
    let mut support = default_support();
    let mut last = Vec::new();
    for tick in 1..=300 {
        let candidate = observed(1, 2.0, tick);
        let input = if tick <= 150 {
            0.2 + 0.1 * candidate.phase.cos()
        } else {
            0.0
        };
        last = support
            .observe(tick as u64 * HOP, &[input], &[candidate])
            .unwrap();
        if tick == 150 {
            assert!(last[0].is_supported());
        }
    }
    assert_eq!(
        last[0].status,
        TemporalSupportStatus::BelowEvidenceThreshold
    );
    assert_eq!(last[0].channels[0].amplitude, 0.0);
    assert_eq!(last[0].channels[0].partial_r_squared, 0.0);
}

#[test]
fn identical_frequency_components_remain_unidentifiable_without_a_winner() {
    let mut support = default_support();
    let mut last = Vec::new();
    for tick in 1..=200 {
        let a = observed(1, 2.0, tick);
        let b = mode(2, 2.0, a.phase + 0.7);
        last = support
            .observe(tick as u64 * HOP, &[0.2 + 0.1 * a.phase.cos()], &[a, b])
            .unwrap();
    }
    assert_eq!(last.len(), 2);
    for diagnostic in &last {
        assert_eq!(
            diagnostic.status,
            TemporalSupportStatus::UnidentifiableTarget
        );
        assert!(!diagnostic.is_supported());
        assert!(diagnostic.target_identifiability.unwrap() < 0.01);
    }
}

#[test]
fn a_new_identity_requires_its_own_observed_phase_history() {
    let mut support = default_support();
    for tick in 1..=200 {
        let a = observed(1, 2.0, tick);
        support
            .observe(tick as u64 * HOP, &[0.2 + 0.1 * a.phase.cos()], &[a])
            .unwrap();
    }
    let a = observed(1, 2.0, 201);
    let b = observed(2, 2.7, 201);
    let diagnostics = support
        .observe(201 * HOP, &[0.2 + 0.1 * a.phase.cos()], &[a, b])
        .unwrap();
    assert!(find(&diagnostics, 1).is_supported());
    let new = find(&diagnostics, 2);
    assert_eq!(new.status, TemporalSupportStatus::InsufficientPhaseHistory);
    assert_eq!(new.observed_phase_sample_count, 1);
    assert!(find(&diagnostics, 1).nuisance_mode_ids.is_empty());
}

#[test]
fn coasting_does_not_write_observed_phase_and_reset_clears_identity_history() {
    let mut support = default_support();
    for tick in 1..=200 {
        let a = observed(1, 2.0, tick);
        support
            .observe(tick as u64 * HOP, &[0.2 + 0.1 * a.phase.cos()], &[a])
            .unwrap();
    }
    let mut coasting = observed(1, 2.0, 201);
    coasting.missing_observations = 1;
    let missing = support.observe(201 * HOP, &[0.2], &[coasting]).unwrap();
    assert_eq!(missing[0].status, TemporalSupportStatus::MissingObservation);
    let active = observed(1, 2.0, 202);
    let resumed = support
        .observe(202 * HOP, &[0.2 + 0.1 * active.phase.cos()], &[active])
        .unwrap();
    assert_eq!(
        resumed[0].status,
        TemporalSupportStatus::InsufficientPhaseHistory
    );
    assert_eq!(
        resumed[0].observed_phase_sample_count + 1,
        resumed[0].required_sample_count
    );

    support.reset();
    let active = observed(1, 2.0, 1);
    let reset = support
        .observe(HOP, &[0.2 + 0.1 * active.phase.cos()], &[active])
        .unwrap();
    assert_eq!(
        reset[0].status,
        TemporalSupportStatus::InsufficientInputHistory
    );
    assert_eq!(reset[0].sample_count, 1);
    assert_eq!(reset[0].observed_phase_sample_count, 1);
    assert_eq!(reset[0].window_start_sample, Some(0));
}

#[test]
fn slow_weak_components_use_their_full_period_scaled_history() {
    let mut support = default_support();
    let hz = 0.0625;
    let required = (3.0 / (hz * DT)).ceil() as usize;
    let mut last = Vec::new();
    for tick in 1..=required {
        let a = observed(1, hz, tick);
        last = support
            .observe(tick as u64 * HOP, &[0.2 + 0.001 * a.phase.cos()], &[a])
            .unwrap();
        if tick < required {
            assert!(!last[0].is_supported());
        }
    }
    assert!(last[0].is_supported());
    assert_eq!(last[0].required_sample_count, required);
    assert_eq!(last[0].sample_count, required);
    assert_eq!(last[0].window_start_sample, Some(0));
    assert!((last[0].channels[0].amplitude - 0.001).abs() < 1e-10);
}

#[test]
fn supplied_phase_history_drives_the_fit_even_when_reported_frequency_ripples() {
    let mut support = default_support();
    let mut last = Vec::new();
    for tick in 1..=300 {
        let t = tick as f64 * DT;
        let mut a = observed(1, 2.0, tick);
        a.frequency_hz = 2.0 + 0.05 * (TAU * 0.7 * t).sin();
        last = support
            .observe(tick as u64 * HOP, &[0.2 + 0.1 * a.phase.cos()], &[a])
            .unwrap();
    }
    assert!(last[0].is_supported());
    assert!((last[0].channels[0].amplitude - 0.1).abs() < 1e-10);
    assert!((last[0].channels[0].partial_r_squared - 1.0).abs() < 1e-10);
}

#[test]
fn integer_windows_prefixes_and_rejected_observations_preserve_state() {
    let base = (1u64 << 53) + 37;
    let mut reference = default_support();
    let mut subject = default_support();
    let mut last = Vec::new();
    for tick in 1..=300 {
        let a = observed(1, 2.0, tick);
        let input = 0.2 + 0.1 * a.phase.cos();
        let boundary = base + tick as u64 * HOP;
        if tick == 200 {
            assert!(subject
                .observe(boundary + HOP, &[input], &[a.clone()])
                .is_err());
            assert!(subject
                .observe(boundary, &[f64::NAN], &[a.clone()])
                .is_err());
            assert!(subject
                .observe(boundary, &[input, input], &[a.clone()])
                .is_err());
            assert!(subject
                .observe(boundary, &[input], &[a.clone(), a.clone()])
                .is_err());
        }
        let expected = reference.observe(boundary, &[input], &[a.clone()]).unwrap();
        last = subject.observe(boundary, &[input], &[a]).unwrap();
        assert_eq!(last, expected);
    }
    let diagnostic = &last[0];
    assert!(diagnostic.is_supported());
    assert_eq!(diagnostic.window_end_sample, base + 300 * HOP);
    assert_eq!(
        diagnostic.window_start_sample,
        Some(base + (300 - diagnostic.required_sample_count as u64) * HOP)
    );
    let encoded = serde_json::to_string(diagnostic).unwrap();
    assert_eq!(
        *diagnostic,
        serde_json::from_str::<TemporalSupportDiagnostic>(&encoded).unwrap()
    );
}

#[test]
fn policy_bounds_and_recipe_are_explicit() {
    let default = CycleBankConfig::default();
    let recipe = temporal_support_recipe(&default);
    assert_eq!(recipe["window_cycles"], 3.0);
    assert_eq!(
        recipe["minimum_component_amplitude"],
        2.0 * default.weak_threshold
    );
    assert_eq!(recipe["minimum_partial_r_squared"], 0.25);
    assert_eq!(recipe["maximum_history_hops"], TEMPORAL_SUPPORT_MAX_HISTORY);
    let mut invalid = default.clone();
    invalid.max_modes = 9;
    assert!(TemporalSupport::new(&invalid).is_err());
    invalid = default.clone();
    invalid.f_min_hz = 0.001;
    assert!(TemporalSupport::new(&invalid).is_err());
    invalid = default;
    invalid.weak_threshold = 0.0;
    assert!(TemporalSupport::new(&invalid).is_err());
}
