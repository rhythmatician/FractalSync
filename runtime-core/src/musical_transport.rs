//! Host-independent musical transport. Times are frames on a caller-selected
//! sample clock, never render frames. See `docs/musical-transport.md`.
use serde::{Deserialize, Serialize};

pub const TRANSPORT_VERSION: &str = "musical-transport/1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Meter {
    pub beats_per_bar: u16,
    pub beat_note: u16,
}

/// Position is in quarter notes from the start of this occurrence. Meter is
/// optional because not every composition has a single meaningful beat grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Position {
    pub quarter_notes: f64,
    pub meter: Option<Meter>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Identity {
    pub composition: Option<String>,
    pub arrangement: Option<String>,
    pub occurrence: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Confidence {
    pub identity: f64,
    pub position: f64,
    pub tempo: f64,
    pub phase: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictedCue {
    pub label: String,
    pub occurrence: String,
    pub event_frame: u64,
    pub uncertainty_frames: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub version: String,
    pub epoch: u64,
    pub event_frame: u64,
    pub available_frame: u64,
    pub identity: Identity,
    pub position: Option<Position>,
    pub tempo_quarter_notes_per_minute: Option<f64>,
    /// Fraction of the current quarter note in [0, 1), when meaningful.
    pub phase: Option<f64>,
    pub confidence: Confidence,
    pub predicted_cues: Vec<PredictedCue>,
}

/// All sources publish snapshots in the same caller-selected sample clock.
pub trait TransportSource {
    fn next_snapshot(&mut self) -> Option<Snapshot>;
}

/// A deterministic source for scripted loss, tempo ramps, repeats and delayed
/// or out-of-order delivery. Reference playback can use the same adapter.
pub struct ScriptedSource {
    events: std::vec::IntoIter<Snapshot>,
}
impl ScriptedSource {
    pub fn new(events: Vec<Snapshot>) -> Self {
        Self {
            events: events.into_iter(),
        }
    }
}
impl TransportSource for ScriptedSource {
    fn next_snapshot(&mut self) -> Option<Snapshot> {
        self.events.next()
    }
}

/// Reject late packets and decay each confidence independently during loss.
pub struct Belief {
    current: Option<Snapshot>,
    sample_rate: f64,
    decay_seconds: f64,
}
impl Belief {
    pub fn new(sample_rate: f64, decay_seconds: f64) -> Option<Self> {
        if !sample_rate.is_finite()
            || sample_rate <= 0.0
            || !decay_seconds.is_finite()
            || decay_seconds <= 0.0
        {
            return None;
        }
        Some(Self {
            current: None,
            sample_rate,
            decay_seconds,
        })
    }
    pub fn ingest(&mut self, snapshot: Snapshot) -> bool {
        if snapshot.version != TRANSPORT_VERSION || snapshot.available_frame < snapshot.event_frame
        {
            return false;
        }
        let c = &snapshot.confidence;
        if [c.identity, c.position, c.tempo, c.phase]
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            || snapshot.position.as_ref().is_some_and(|p| {
                !p.quarter_notes.is_finite()
                    || p.quarter_notes < 0.0
                    || p.meter
                        .as_ref()
                        .is_some_and(|m| m.beats_per_bar == 0 || !m.beat_note.is_power_of_two())
            })
            || snapshot
                .tempo_quarter_notes_per_minute
                .is_some_and(|v| !v.is_finite() || v <= 0.0)
            || snapshot
                .phase
                .is_some_and(|v| !v.is_finite() || !(0.0..1.0).contains(&v))
        {
            return false;
        }
        if let Some(old) = &self.current {
            if snapshot.epoch < old.epoch
                || (snapshot.epoch == old.epoch && snapshot.event_frame <= old.event_frame)
                || snapshot.available_frame < old.available_frame
            {
                return false;
            }
        }
        self.current = Some(snapshot);
        true
    }
    /// Returns a held position with decayed confidence, or None before the
    /// packet becomes available. Consumers decide when confidence is usable.
    pub fn at(&self, frame: u64) -> Option<Snapshot> {
        let mut value = self.current.clone()?;
        if frame < value.available_frame {
            return None;
        }
        let age = (frame - value.event_frame) as f64 / self.sample_rate;
        let factor = (-age / self.decay_seconds).exp();
        value.confidence.identity *= factor;
        value.confidence.position *= factor;
        value.confidence.tempo *= factor;
        value.confidence.phase *= factor;
        Some(value)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    pub label: String,
    pub position: f64,
}

/// Committed progression only changes when a consumer explicitly advances it.
#[derive(Default)]
pub struct CueProgression {
    current: Option<(u64, String, f64)>,
}
impl CueProgression {
    pub fn advance(
        &mut self,
        epoch: u64,
        occurrence: &str,
        position: f64,
        cues: &[Cue],
    ) -> Vec<Cue> {
        if !position.is_finite() {
            return vec![];
        }
        let previous = match &self.current {
            Some((old_epoch, _, _)) if epoch < *old_epoch => return vec![],
            Some((old_epoch, old_occurrence, old_position))
                if epoch == *old_epoch && old_occurrence == occurrence =>
            {
                *old_position
            }
            Some((old_epoch, old_occurrence, _))
                if epoch == *old_epoch && old_occurrence != occurrence =>
            {
                return vec![]
            }
            _ => {
                self.current = Some((epoch, occurrence.to_owned(), position));
                return vec![];
            }
        };
        let high_water = previous.max(position);
        self.current = Some((epoch, occurrence.to_owned(), high_water));
        cues.iter()
            .filter(|cue| cue.position > previous && cue.position <= high_water)
            .cloned()
            .collect()
    }
}

/// Linear score automation in occurrence-local quarter notes. Outside the
/// endpoints the value is held. Callers choose whether belief is trustworthy.
pub fn automation(position: f64, start: (f64, f64), end: (f64, f64)) -> Option<f64> {
    if !position.is_finite()
        || !start.0.is_finite()
        || !start.1.is_finite()
        || !end.0.is_finite()
        || !end.1.is_finite()
        || end.0 <= start.0
    {
        return None;
    }
    let t = ((position - start.0) / (end.0 - start.0)).clamp(0.0, 1.0);
    Some(start.1 + t * (end.1 - start.1))
}
