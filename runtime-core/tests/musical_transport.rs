use runtime_core::musical_transport::*;

#[test]
fn corrections_do_not_replay_cues_and_repeat_is_a_new_occurrence() {
    let mut progression = CueProgression::default();
    let cue = Cue {
        label: "chorus".into(),
        position: 2.0,
    };
    assert!(progression
        .advance(1, "verse-1", 1.0, &[cue.clone()])
        .is_empty());
    assert_eq!(
        progression.advance(1, "verse-1", 2.1, &[cue.clone()]).len(),
        1
    );
    assert!(progression
        .advance(1, "verse-1", 1.9, &[cue.clone()])
        .is_empty());
    assert!(progression
        .advance(1, "verse-1", 2.2, &[cue.clone()])
        .is_empty());
    progression.advance(2, "verse-2", 1.0, &[cue.clone()]);
    assert_eq!(progression.advance(2, "verse-2", 2.1, &[cue]).len(), 1);
}

fn snapshot(epoch: u64, event: u64, available: u64, position: f64, tempo: f64) -> Snapshot {
    Snapshot {
        version: TRANSPORT_VERSION.into(),
        epoch,
        event_frame: event,
        available_frame: available,
        identity: Identity {
            composition: Some("song".into()),
            arrangement: None,
            occurrence: Some(format!("verse-{epoch}")),
        },
        position: Some(Position {
            quarter_notes: position,
            meter: Some(Meter {
                beats_per_bar: 4,
                beat_note: 4,
            }),
        }),
        tempo_quarter_notes_per_minute: Some(tempo),
        phase: Some(position.fract()),
        confidence: Confidence {
            identity: 0.5,
            position: 1.0,
            tempo: 1.0,
            phase: 1.0,
        },
        predicted_cues: vec![],
    }
}

#[test]
fn scripted_ramp_loss_late_packet_and_recovery_drive_automation() {
    let mut source = ScriptedSource::new(vec![
        snapshot(1, 0, 0, 0.0, 90.0),
        snapshot(1, 48_000, 48_000, 2.0, 120.0),
        snapshot(1, 24_000, 60_000, 1.0, 100.0),
        snapshot(1, 96_000, 96_000, 4.0, 140.0),
        snapshot(2, 120_000, 120_000, 0.0, 100.0),
    ]);
    let mut belief = Belief::new(48_000.0, 1.0).unwrap();
    assert!(belief.ingest(source.next_snapshot().unwrap()));
    assert!(belief.ingest(source.next_snapshot().unwrap()));
    let held = belief.at(72_000).unwrap();
    assert!(held.confidence.position < 1.0);
    assert_eq!(
        automation(held.position.unwrap().quarter_notes, (0.0, 0.0), (4.0, 1.0)),
        Some(0.5)
    );
    assert!(!belief.ingest(source.next_snapshot().unwrap()));
    assert!(belief.ingest(source.next_snapshot().unwrap()));
    assert_eq!(belief.at(96_000).unwrap().confidence.position, 1.0);
    assert!(belief.ingest(source.next_snapshot().unwrap()));
    assert_eq!(
        belief.at(120_000).unwrap().position.unwrap().quarter_notes,
        0.0
    );
}
