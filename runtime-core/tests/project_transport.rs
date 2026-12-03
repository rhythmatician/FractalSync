use runtime_core::project_transport::{
    AutomationClock, CompiledTransport, MeterChange, ProjectTransport, TempoChange, VERSION,
};
use serde_json::json;

fn authored_map() -> ProjectTransport {
    ProjectTransport {
        version: VERSION.into(),
        tempo_changes: vec![
            TempoChange {
                quarter_notes: 0.0,
                quarter_notes_per_minute: 120.0,
            },
            TempoChange {
                quarter_notes: 8.0,
                quarter_notes_per_minute: 90.0,
            },
            TempoChange {
                quarter_notes: 20.0,
                quarter_notes_per_minute: 150.0,
            },
        ],
        meter_changes: vec![
            MeterChange {
                quarter_notes: 0.0,
                beats_per_bar: 4,
                beat_note: 4,
            },
            MeterChange {
                quarter_notes: 8.0,
                beats_per_bar: 7,
                beat_note: 8,
            },
            MeterChange {
                quarter_notes: 15.0,
                beats_per_bar: 6,
                beat_note: 8,
            },
            MeterChange {
                quarter_notes: 24.0,
                beats_per_bar: 3,
                beat_note: 4,
            },
        ],
    }
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-13 * expected.abs().max(1.0),
        "expected {expected}, got {actual}"
    );
}

#[test]
fn default_map_and_explicit_clock_units() {
    let map = ProjectTransport::default();
    assert_eq!(map.version, VERSION);
    let transport = CompiledTransport::compile(&map).unwrap();
    assert_eq!(transport.seconds_to_quarter_notes(3.0).unwrap(), 6.0);
    assert_eq!(transport.quarter_notes_to_seconds(6.0).unwrap(), 3.0);
    assert_eq!(
        transport
            .clock_position(AutomationClock::SongSeconds, 3.0)
            .unwrap(),
        3.0
    );
    assert_eq!(
        transport
            .clock_position(AutomationClock::ScoreQuarterNotes, 3.0)
            .unwrap(),
        6.0
    );
    assert_eq!(
        serde_json::to_value(AutomationClock::ScoreQuarterNotes).unwrap(),
        json!("score_quarter_notes")
    );
    let first = transport.position_at_seconds(0.0).unwrap();
    assert_eq!((first.bar, first.beat), (1, 1.0));
    assert!(transport.tempo_discontinuities().is_empty());
}

#[test]
fn tempo_changes_integrate_once_and_round_trip_both_directions() {
    let transport = CompiledTransport::compile(&authored_map()).unwrap();
    for (quarter_notes, seconds) in [
        (0.0, 0.0),
        (1.0, 0.5),
        (8.0, 4.0),
        (9.5, 5.0),
        (15.0, 26.0 / 3.0),
        (20.0, 12.0),
        (35.0, 18.0),
    ] {
        near(
            transport.quarter_notes_to_seconds(quarter_notes).unwrap(),
            seconds,
        );
        near(
            transport.seconds_to_quarter_notes(seconds).unwrap(),
            quarter_notes,
        );
    }
    for tick in 0..=4096 {
        let quarter_notes = f64::from(tick) / 64.0;
        let seconds = transport.quarter_notes_to_seconds(quarter_notes).unwrap();
        near(
            transport.seconds_to_quarter_notes(seconds).unwrap(),
            quarter_notes,
        );
        let seconds = f64::from(tick) / 73.0;
        let quarter_notes = transport.seconds_to_quarter_notes(seconds).unwrap();
        near(
            transport.quarter_notes_to_seconds(quarter_notes).unwrap(),
            seconds,
        );
    }
}

#[test]
fn tempo_boundaries_are_right_continuous_without_rounding_across_them() {
    let transport = CompiledTransport::compile(&authored_map()).unwrap();
    for (quarter_notes, seconds, before_tempo, after_tempo) in [
        (8.0_f64, 4.0_f64, 120.0, 90.0),
        (20.0_f64, 12.0_f64, 90.0, 150.0),
    ] {
        let before_seconds = f64::from_bits(seconds.to_bits() - 1);
        let before_quarter = f64::from_bits(quarter_notes.to_bits() - 1);
        assert!(transport.seconds_to_quarter_notes(before_seconds).unwrap() < quarter_notes);
        assert!(transport.quarter_notes_to_seconds(before_quarter).unwrap() < seconds);
        assert_eq!(
            transport.seconds_to_quarter_notes(seconds).unwrap(),
            quarter_notes
        );
        assert_eq!(
            transport.quarter_notes_to_seconds(quarter_notes).unwrap(),
            seconds
        );
        assert_eq!(
            transport
                .position_at_seconds(before_seconds)
                .unwrap()
                .quarter_notes_per_minute,
            before_tempo
        );
        assert_eq!(
            transport
                .position_at_seconds(seconds)
                .unwrap()
                .quarter_notes_per_minute,
            after_tempo
        );
        assert_eq!(
            transport
                .position_at_quarter_notes(before_quarter)
                .unwrap()
                .quarter_notes_per_minute,
            before_tempo
        );
        assert_eq!(
            transport
                .position_at_quarter_notes(quarter_notes)
                .unwrap()
                .quarter_notes_per_minute,
            after_tempo
        );
    }
}

#[test]
fn bars_continue_across_meter_changes_and_beats_use_the_meter_denominator() {
    let transport = CompiledTransport::compile(&authored_map()).unwrap();
    for (quarter_notes, bar, beat, beats_per_bar, beat_note) in [
        (0.0, 1, 1.0, 4, 4),
        (4.0, 2, 1.0, 4, 4),
        (8.0, 3, 1.0, 7, 8),
        (8.75, 3, 2.5, 7, 8),
        (11.5, 4, 1.0, 7, 8),
        (15.0, 5, 1.0, 6, 8),
        (16.0, 5, 3.0, 6, 8),
        (18.0, 6, 1.0, 6, 8),
        (20.0, 6, 5.0, 6, 8),
        (21.0, 7, 1.0, 6, 8),
        (24.0, 8, 1.0, 3, 4),
        (24.5, 8, 1.5, 3, 4),
    ] {
        let position = transport.position_at_quarter_notes(quarter_notes).unwrap();
        assert_eq!((position.bar, position.beat), (bar, beat));
        assert_eq!(
            (position.beats_per_bar, position.beat_note),
            (beats_per_bar, beat_note)
        );
    }
}

#[test]
fn meter_and_bar_boundaries_choose_new_bar_only_at_the_boundary() {
    let transport = CompiledTransport::compile(&authored_map()).unwrap();
    for (quarter_notes, new_bar, previous_numerator) in [
        (4.0_f64, 2, 4),
        (8.0_f64, 3, 4),
        (11.5_f64, 4, 7),
        (15.0_f64, 5, 7),
        (18.0_f64, 6, 6),
        (24.0_f64, 8, 6),
    ] {
        let before = transport
            .position_at_quarter_notes(f64::from_bits(quarter_notes.to_bits() - 1))
            .unwrap();
        assert_eq!(before.bar, new_bar - 1);
        assert!(before.beat < f64::from(previous_numerator) + 1.0);
        assert!(before.beat > f64::from(previous_numerator));
        let at = transport.position_at_quarter_notes(quarter_notes).unwrap();
        assert_eq!((at.bar, at.beat), (new_bar, 1.0));
    }
}

#[test]
fn tempo_discontinuities_exclude_redundant_events_and_do_not_claim_c3() {
    let mut map = authored_map();
    map.tempo_changes.insert(
        1,
        TempoChange {
            quarter_notes: 4.0,
            quarter_notes_per_minute: 120.0,
        },
    );
    let transport = CompiledTransport::compile(&map).unwrap();
    assert_eq!(transport.tempo_discontinuities(), &[8.0, 20.0]);
    // A score-linear curve x(q)=q has nonzero score velocity. Composing it
    // across q=8 changes song-second velocity from 2 to 1.5. Project binding
    // validation must require a zero-jet node there rather than asserting C³.
    let delta = 1e-5;
    let before = (8.0 - transport.seconds_to_quarter_notes(4.0 - delta).unwrap()) / delta;
    let after = (transport.seconds_to_quarter_notes(4.0 + delta).unwrap() - 8.0) / delta;
    assert!((before - 2.0).abs() < 1e-8);
    assert!((after - 1.5).abs() < 1e-8);
}

#[test]
fn map_roundtrips_with_explicit_version_and_rejects_unknown_fields() {
    let map = authored_map();
    let encoded = serde_json::to_string(&map).unwrap();
    let decoded: ProjectTransport = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, map);
    decoded.validate().unwrap();
    let mut value = serde_json::to_value(&map).unwrap();
    value["tempo_changes"][0]["bpm"] = json!(120);
    assert!(serde_json::from_value::<ProjectTransport>(value).is_err());
    let mut value = serde_json::to_value(&map).unwrap();
    value["confidence"] = json!(1.0);
    assert!(serde_json::from_value::<ProjectTransport>(value).is_err());
    let mut unsupported = map;
    unsupported.version = "project-transport/999".into();
    assert!(unsupported.validate().unwrap_err().contains("unsupported"));
}

#[test]
fn missing_zero_events_or_empty_maps_are_rejected() {
    let mut map = ProjectTransport::default();
    map.tempo_changes.clear();
    assert!(map.validate().is_err());
    map = ProjectTransport::default();
    map.meter_changes.clear();
    assert!(map.validate().is_err());
    map = ProjectTransport::default();
    map.tempo_changes[0].quarter_notes = 1.0;
    assert!(map.validate().unwrap_err().contains("zero"));
    map = ProjectTransport::default();
    map.meter_changes[0].quarter_notes = 4.0;
    assert!(map.validate().unwrap_err().contains("zero"));
}

#[test]
fn unordered_duplicate_or_invalid_tempo_events_are_rejected() {
    for position in [-1.0, f64::NAN, f64::INFINITY] {
        let mut map = ProjectTransport::default();
        map.tempo_changes[0].quarter_notes = position;
        assert!(map.validate().is_err());
    }
    for tempo in [0.0, -120.0, f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        let mut map = ProjectTransport::default();
        map.tempo_changes[0].quarter_notes_per_minute = tempo;
        assert!(map.validate().is_err());
    }
    let mut map = authored_map();
    map.tempo_changes[2].quarter_notes = 8.0;
    assert!(map.validate().unwrap_err().contains("strictly ordered"));
    map.tempo_changes[2].quarter_notes = 7.0;
    assert!(map.validate().unwrap_err().contains("strictly ordered"));
    map.tempo_changes[2].quarter_notes = f64::MAX;
    map.tempo_changes[1].quarter_notes_per_minute = 0.1;
    assert!(map
        .validate()
        .unwrap_err()
        .contains("finite and distinguishable"));
}

#[test]
fn invalid_meters_and_partial_bar_changes_are_rejected() {
    for (numerator, denominator) in [(0, 4), (4, 0), (4, 3), (7, 7)] {
        let mut map = ProjectTransport::default();
        map.meter_changes[0].beats_per_bar = numerator;
        map.meter_changes[0].beat_note = denominator;
        assert!(map.validate().is_err());
    }
    for position in [-1.0, f64::NAN, f64::INFINITY, 0.0, 3.0, 7.999999999999999] {
        let mut map = authored_map();
        map.meter_changes[1].quarter_notes = position;
        assert!(
            map.validate().is_err(),
            "accepted invalid meter position {position}"
        );
    }
    let mut map = authored_map();
    map.meter_changes[2].quarter_notes = 14.0;
    assert!(map.validate().unwrap_err().contains("whole bar"));
}

#[test]
fn queries_reject_invalid_values_and_overflow_instead_of_saturating() {
    let transport = CompiledTransport::compile(&authored_map()).unwrap();
    for value in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(transport.seconds_to_quarter_notes(value).is_err());
        assert!(transport.quarter_notes_to_seconds(value).is_err());
        assert!(transport.position_at_seconds(value).is_err());
        assert!(transport
            .clock_position(AutomationClock::SongSeconds, value)
            .is_err());
    }
    assert!(transport.seconds_to_quarter_notes(f64::MAX).is_err());
    assert!(transport.position_at_quarter_notes(1e30).is_err());
    let mut slow = ProjectTransport::default();
    slow.tempo_changes[0].quarter_notes_per_minute = 0.1;
    assert!(CompiledTransport::compile(&slow)
        .unwrap()
        .quarter_notes_to_seconds(f64::MAX)
        .is_err());
}

#[test]
fn seek_order_and_query_cadence_do_not_change_reference_positions() {
    let transport = CompiledTransport::compile(&authored_map()).unwrap();
    let times = [0.0, 0.2, 3.99, 4.0, 4.1, 8.0, 11.999, 12.0, 16.0, 50.0];
    let sequential: Vec<_> = times
        .iter()
        .map(|&time| transport.position_at_seconds(time).unwrap())
        .collect();
    for index in [9, 2, 6, 0, 3, 8, 5, 1, 7, 4] {
        assert_eq!(
            transport.position_at_seconds(times[index]).unwrap(),
            sequential[index]
        );
    }
    for frame in 0..=120 {
        let time_30fps = f64::from(frame) / 30.0;
        let time_120fps = f64::from(frame * 4) / 120.0;
        assert_eq!(
            transport.position_at_seconds(time_30fps).unwrap(),
            transport.position_at_seconds(time_120fps).unwrap()
        );
    }
}
