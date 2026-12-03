//! Deterministic reference transport for authored native projects.
//!
//! Musical positions use fractional quarter notes and tempos use quarter notes
//! per minute, matching the transport-source contract proposed in #300/#305.
//! This map is an authored reference source. It does not estimate live score
//! position, publish confidence, commit cues, or change the sample clock used
//! by audio analysis and Physics.
//!
//! Version 1 has piecewise-constant tempos. Position is continuous, but its
//! derivatives can jump at a tempo change. A C³ score curve remains C³ in song
//! seconds only when its first three score derivatives vanish at each such
//! change (or the curve is held there). Callers must validate that condition;
//! choosing a score clock alone is not a continuity guarantee.
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const VERSION: &str = "project-transport/1";

// Beyond this range f64 cannot represent every integer bar number. Reject
// positions that cannot produce an unambiguous bar label instead of saturating.
const MAX_EXACT_INTEGER: f64 = 9_007_199_254_740_991.0;

/// The independent variable of authored automation, including the units of
/// its velocity, acceleration and jerk. Audio source sampling stays in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomationClock {
    #[default]
    SongSeconds,
    ScoreQuarterNotes,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectTransport {
    pub version: String,
    /// The first event must be at quarter note zero. Events are strictly ordered.
    pub tempo_changes: Vec<TempoChange>,
    /// Meter changes must fall on whole bar boundaries of the preceding meter.
    pub meter_changes: Vec<MeterChange>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TempoChange {
    pub quarter_notes: f64,
    pub quarter_notes_per_minute: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeterChange {
    pub quarter_notes: f64,
    pub beats_per_bar: u16,
    /// Denominator of the time signature: 4 is a quarter note, 8 an eighth note.
    pub beat_note: u16,
}

/// Bars and beats are one based. `beat` is fractional in the meter's denominator
/// unit, so 6/8 has six eighth-note beats here, not two inferred compound beats.
/// Musical grouping and polymetric phase remain separate authoring concerns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MusicalPosition {
    pub seconds: f64,
    pub quarter_notes: f64,
    pub bar: u64,
    pub beat: f64,
    pub beats_per_bar: u16,
    pub beat_note: u16,
    pub quarter_notes_per_minute: f64,
}

impl Default for ProjectTransport {
    fn default() -> Self {
        Self {
            version: VERSION.into(),
            tempo_changes: vec![TempoChange {
                quarter_notes: 0.0,
                quarter_notes_per_minute: 120.0,
            }],
            meter_changes: vec![MeterChange {
                quarter_notes: 0.0,
                beats_per_bar: 4,
                beat_note: 4,
            }],
        }
    }
}

impl ProjectTransport {
    pub fn validate(&self) -> Result<(), String> {
        CompiledTransport::compile(self).map(|_| ())
    }
}

#[derive(Clone, Debug)]
struct TempoSegment {
    quarter_notes: f64,
    seconds: f64,
    quarter_notes_per_minute: f64,
    seconds_per_quarter_note: f64,
}

#[derive(Clone, Debug)]
struct MeterSegment {
    quarter_notes: f64,
    first_bar: u64,
    beats_per_bar: u16,
    beat_note: u16,
    quarter_notes_per_beat: f64,
    quarter_notes_per_bar: f64,
}

/// Indexed once at project compilation. Mapping queries use binary search and
/// do not integrate tempo changes again, scan the project graph, or depend on
/// prior playback, render frame rate, seek order, or mutable clock state.
/// Clones share the immutable indices so each compiled curve can retain its
/// certified transport without copying every tempo and meter event.
#[derive(Clone, Debug)]
pub struct CompiledTransport {
    tempos: Arc<Vec<TempoSegment>>,
    meters: Arc<Vec<MeterSegment>>,
    tempo_discontinuities: Arc<Vec<f64>>,
}

impl CompiledTransport {
    pub(crate) fn maximum_clock_rate(&self, clock:AutomationClock)->f64 {
        match clock {
            AutomationClock::SongSeconds=>1.0,
            AutomationClock::ScoreQuarterNotes=>self.tempos.iter()
                .map(|tempo|tempo.seconds_per_quarter_note.recip()).fold(0.0,f64::max),
        }
    }

    pub fn compile(map: &ProjectTransport) -> Result<Self, String> {
        if map.version != VERSION {
            return Err(format!(
                "unsupported project transport version: {}",
                map.version
            ));
        }
        if map.tempo_changes.is_empty() || map.meter_changes.is_empty() {
            return Err(
                "project transport requires tempo and meter events at quarter note zero".into(),
            );
        }

        let mut tempos: Vec<TempoSegment> = Vec::with_capacity(map.tempo_changes.len());
        let mut tempo_discontinuities = Vec::new();
        for event in &map.tempo_changes {
            nonnegative_finite(event.quarter_notes, "tempo position")?;
            let seconds_per_quarter_note = 60.0 / event.quarter_notes_per_minute;
            if !event.quarter_notes_per_minute.is_finite()
                || event.quarter_notes_per_minute <= 0.0
                || !seconds_per_quarter_note.is_finite()
                || seconds_per_quarter_note <= 0.0
            {
                return Err(
                    "tempo must be finite and positive with a representable duration".into(),
                );
            }
            let seconds = match tempos.last() {
                None if event.quarter_notes == 0.0 => 0.0,
                None => return Err("first tempo event must be at quarter note zero".into()),
                Some(previous) => {
                    if event.quarter_notes <= previous.quarter_notes {
                        return Err("tempo events must be strictly ordered by quarter note".into());
                    }
                    let seconds = previous.seconds
                        + (event.quarter_notes - previous.quarter_notes)
                            * previous.seconds_per_quarter_note;
                    if !seconds.is_finite() || seconds <= previous.seconds {
                        return Err(
                            "tempo event times must remain finite and distinguishable".into()
                        );
                    }
                    if event.quarter_notes_per_minute != previous.quarter_notes_per_minute {
                        tempo_discontinuities.push(event.quarter_notes);
                    }
                    seconds
                }
            };
            tempos.push(TempoSegment {
                quarter_notes: event.quarter_notes,
                seconds,
                quarter_notes_per_minute: event.quarter_notes_per_minute,
                seconds_per_quarter_note,
            });
        }

        let mut meters: Vec<MeterSegment> = Vec::with_capacity(map.meter_changes.len());
        for event in &map.meter_changes {
            nonnegative_finite(event.quarter_notes, "meter position")?;
            if event.beats_per_bar == 0 || !event.beat_note.is_power_of_two() {
                return Err(
                    "meter requires a positive numerator and a power-of-two denominator".into(),
                );
            }
            let first_bar = match meters.last() {
                None if event.quarter_notes == 0.0 => 1,
                None => return Err("first meter event must be at quarter note zero".into()),
                Some(previous) => {
                    if event.quarter_notes <= previous.quarter_notes {
                        return Err("meter events must be strictly ordered by quarter note".into());
                    }
                    let bars = (event.quarter_notes - previous.quarter_notes)
                        / previous.quarter_notes_per_bar;
                    let whole_bars = bars.round();
                    // Whole bars have exactly representable dyadic quarter-note
                    // positions. Comparing the reconstructed boundary avoids a
                    // tolerance that could silently accept a partial bar.
                    if !whole_bars.is_finite()
                        || whole_bars < 1.0
                        || whole_bars > MAX_EXACT_INTEGER
                        || previous.quarter_notes + whole_bars * previous.quarter_notes_per_bar
                            != event.quarter_notes
                    {
                        return Err("meter changes must occur at whole bar boundaries".into());
                    }
                    let first_bar = previous.first_bar + whole_bars as u64;
                    if first_bar as f64 > MAX_EXACT_INTEGER {
                        return Err("meter map exceeds exactly representable bar numbers".into());
                    }
                    first_bar
                }
            };
            let quarter_notes_per_beat = 4.0 / f64::from(event.beat_note);
            if event.quarter_notes + quarter_notes_per_beat <= event.quarter_notes {
                return Err(
                    "meter beats must remain distinguishable at their score position".into(),
                );
            }
            meters.push(MeterSegment {
                quarter_notes: event.quarter_notes,
                first_bar,
                beats_per_bar: event.beats_per_bar,
                beat_note: event.beat_note,
                quarter_notes_per_beat,
                quarter_notes_per_bar: f64::from(event.beats_per_bar) * quarter_notes_per_beat,
            });
        }

        Ok(Self {
            tempos: Arc::new(tempos),
            meters: Arc::new(meters),
            tempo_discontinuities: Arc::new(tempo_discontinuities),
        })
    }

    /// Quarter-note positions where playback speed changes. Repeating the same
    /// tempo in adjacent events is not a derivative discontinuity.
    pub fn tempo_discontinuities(&self) -> &[f64] {
        &self.tempo_discontinuities
    }

    /// At an event boundary the new tempo applies. Before zero, NaN, infinity,
    /// and arithmetic overflow are errors. After the last event its tempo holds.
    pub fn seconds_to_quarter_notes(&self, seconds: f64) -> Result<f64, String> {
        nonnegative_finite(seconds, "song seconds")?;
        let index = self
            .tempos
            .partition_point(|segment| segment.seconds <= seconds)
            - 1;
        let segment = &self.tempos[index];
        let mut quarter_notes =
            segment.quarter_notes + (seconds - segment.seconds) / segment.seconds_per_quarter_note;
        if !quarter_notes.is_finite() {
            return Err("musical position exceeds finite precision".into());
        }
        // Rounding must not move a query from the open left interval onto the
        // next event. Exact cached event times still select the right interval.
        if let Some(next) = self.tempos.get(index + 1) {
            if quarter_notes >= next.quarter_notes {
                quarter_notes = previous_positive_float(next.quarter_notes);
            }
        }
        Ok(quarter_notes)
    }

    pub fn quarter_notes_to_seconds(&self, quarter_notes: f64) -> Result<f64, String> {
        nonnegative_finite(quarter_notes, "musical position")?;
        let index = self
            .tempos
            .partition_point(|segment| segment.quarter_notes <= quarter_notes)
            - 1;
        let segment = &self.tempos[index];
        let mut seconds = segment.seconds
            + (quarter_notes - segment.quarter_notes) * segment.seconds_per_quarter_note;
        if !seconds.is_finite() {
            return Err("song seconds exceed finite precision".into());
        }
        if let Some(next) = self.tempos.get(index + 1) {
            if seconds >= next.seconds {
                seconds = previous_positive_float(next.seconds);
            }
        }
        Ok(seconds)
    }

    pub fn clock_position(&self, clock: AutomationClock, seconds: f64) -> Result<f64, String> {
        match clock {
            AutomationClock::SongSeconds => {
                nonnegative_finite(seconds, "song seconds")?;
                Ok(seconds)
            }
            AutomationClock::ScoreQuarterNotes => self.seconds_to_quarter_notes(seconds),
        }
    }

    /// Reference tempo in quarter notes per minute. This query does not require
    /// bar/beat formatting or introduce a new clock authority.
    pub fn tempo_at_seconds(&self, seconds: f64) -> Result<f64, String> {
        nonnegative_finite(seconds, "song seconds")?;
        let index = self
            .tempos
            .partition_point(|segment| segment.seconds <= seconds)
            - 1;
        Ok(self.tempos[index].quarter_notes_per_minute)
    }

    pub fn position_at_seconds(&self, seconds: f64) -> Result<MusicalPosition, String> {
        let quarter_notes = self.seconds_to_quarter_notes(seconds)?;
        self.make_position(seconds, quarter_notes)
    }

    pub fn position_at_quarter_notes(&self, quarter_notes: f64) -> Result<MusicalPosition, String> {
        let seconds = self.quarter_notes_to_seconds(quarter_notes)?;
        self.make_position(seconds, quarter_notes)
    }

    fn make_position(&self, seconds: f64, quarter_notes: f64) -> Result<MusicalPosition, String> {
        let meter_index = self
            .meters
            .partition_point(|segment| segment.quarter_notes <= quarter_notes)
            - 1;
        let meter = &self.meters[meter_index];
        let mut bar_offset =
            ((quarter_notes - meter.quarter_notes) / meter.quarter_notes_per_bar).floor();
        if !bar_offset.is_finite() || bar_offset > MAX_EXACT_INTEGER - meter.first_bar as f64 {
            return Err("musical position exceeds exactly representable bar numbers".into());
        }
        let mut bar_start = meter.quarter_notes + bar_offset * meter.quarter_notes_per_bar;
        // Preserve the side of a bar boundary if division rounded a value just
        // below it to an integer. Compare in the original quarter-note domain.
        if bar_start > quarter_notes {
            bar_offset -= 1.0;
            bar_start = meter.quarter_notes + bar_offset * meter.quarter_notes_per_bar;
        } else {
            let next_bar_start =
                meter.quarter_notes + (bar_offset + 1.0) * meter.quarter_notes_per_bar;
            if next_bar_start <= quarter_notes {
                bar_offset += 1.0;
                bar_start = next_bar_start;
            }
        }
        let bar = meter.first_bar + bar_offset as u64;
        if bar as f64 > MAX_EXACT_INTEGER {
            return Err("musical position exceeds exactly representable bar numbers".into());
        }
        if bar_start + meter.quarter_notes_per_beat <= bar_start {
            return Err("meter beats are not distinguishable at this score position".into());
        }
        let beat = (1.0 + (quarter_notes - bar_start) / meter.quarter_notes_per_beat).min(
            previous_positive_float(f64::from(meter.beats_per_bar) + 1.0),
        );
        let tempo_index = self
            .tempos
            .partition_point(|segment| segment.quarter_notes <= quarter_notes)
            - 1;
        Ok(MusicalPosition {
            seconds,
            quarter_notes,
            bar,
            beat,
            beats_per_bar: meter.beats_per_bar,
            beat_note: meter.beat_note,
            quarter_notes_per_minute: self.tempos[tempo_index].quarter_notes_per_minute,
        })
    }
}

fn nonnegative_finite(value: f64, label: &str) -> Result<(), String> {
    if !value.is_finite() || value < 0.0 {
        return Err(format!("{label} must be finite and nonnegative"));
    }
    Ok(())
}

// All callers pass strictly positive finite event positions, times, or beat
// counts. Avoid requiring a newer standard library solely for f64::next_down.
fn previous_positive_float(value: f64) -> f64 {
    debug_assert!(value.is_finite() && value > 0.0);
    f64::from_bits(value.to_bits() - 1)
}
