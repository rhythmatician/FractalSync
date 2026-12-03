#!/usr/bin/env python3
"""Extract an auditable symbolic reference; never a runtime/training authority.

This offline diagnostic preserves the supplied transcription's tick coordinates
and raw metadata. Its meter labels are source claims, not acoustic ground truth.
Requires mido==1.3.3. Detailed note data belongs outside the repository; the
optional summary contains provenance, counts and a bounded late-pattern audit.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import mido


@dataclass(frozen=True)
class TempoEvent:
    tick: int
    track: int
    event: int
    microseconds_per_quarter: int


@dataclass(frozen=True)
class SignatureEvent:
    tick: int
    track: int
    event: int
    numerator: int
    denominator: int
    clocks_per_click: int
    notated_32nd_notes_per_beat: int


@dataclass(frozen=True)
class TempoSegment:
    tick: int
    microseconds_per_quarter: int
    seconds: Fraction


class TempoMap:
    """Exact piecewise tempo integration for PPQ-based SMF types 0 and 1.

    Events are ordered by (tick, track, within-track event). At a shared tick,
    the final event in that order wins. Conflicts are separately retained in
    the export; this deterministic convention does not resolve author intent.
    """

    def __init__(self, ppq: int, events: list[TempoEvent]):
        if ppq <= 0:
            raise ValueError("PPQ must be positive; SMPTE timing is unsupported")
        self.ppq = ppq
        self.segments = [TempoSegment(0, 500000, Fraction(0))]
        for event in sorted(events, key=lambda e: (e.tick, e.track, e.event)):
            if event.tick < 0 or event.microseconds_per_quarter <= 0:
                raise ValueError("Negative tick or non-positive tempo")
            prior = self.segments[-1]
            seconds = prior.seconds + Fraction(
                (event.tick - prior.tick) * prior.microseconds_per_quarter,
                ppq * 1_000_000,
            )
            segment = TempoSegment(event.tick, event.microseconds_per_quarter, seconds)
            if event.tick == prior.tick:
                self.segments[-1] = segment
            else:
                self.segments.append(segment)
        self.starts = [s.tick for s in self.segments]

    def exact_seconds(self, tick: int) -> Fraction:
        if tick < 0:
            raise ValueError("Negative tick")
        segment = self.segments[bisect_right(self.starts, tick) - 1]
        return segment.seconds + Fraction(
            (tick - segment.tick) * segment.microseconds_per_quarter,
            self.ppq * 1_000_000,
        )

    def seconds(self, tick: int) -> float:
        return float(self.exact_seconds(tick))


@dataclass
class Note:
    track: int
    channel: int
    pitch: int
    velocity: int
    program: int
    on_tick: int
    on_event: int
    off_tick: int | None = None
    off_event: int | None = None
    off_kind: str | None = None
    release_velocity: int | None = None
    on_seconds: float = 0.0
    off_seconds: float | None = None


def fraction_pair(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collision_records(events: list[TempoEvent] | list[SignatureEvent]) -> list[dict]:
    by_tick: dict[int, list] = defaultdict(list)
    for event in sorted(events, key=lambda e: (e.tick, e.track, e.event)):
        by_tick[event.tick].append(event)
    return [
        {"tick": tick, "events": [asdict(e) for e in group],
         "selected": asdict(group[-1]),
         "cross_track": len({e.track for e in group}) > 1}
        for tick, group in sorted(by_tick.items()) if len(group) > 1
    ]


def meter_intervals(
    events: list[SignatureEvent], end_tick: int, tempo: TempoMap,
) -> list[dict]:
    """Return metadata intervals; do not mistake event counts for bar counts."""
    effective = [SignatureEvent(0, -1, -1, 4, 4, 24, 8)]
    for event in sorted(events, key=lambda e: (e.tick, e.track, e.event)):
        if event.tick == effective[-1].tick:
            effective[-1] = event
        else:
            effective.append(event)
    records = []
    for i, event in enumerate(effective):
        stop = effective[i + 1].tick if i + 1 < len(effective) else end_tick
        nominal_bar = Fraction(tempo.ppq * 4 * event.numerator, event.denominator)
        span_bars = Fraction(stop - event.tick) / nominal_bar
        records.append({
            **asdict(event), "end_tick": stop,
            "start_seconds": tempo.seconds(event.tick),
            "end_seconds": tempo.seconds(stop),
            "nominal_bar_ticks_fraction": fraction_pair(nominal_bar),
            "span_nominal_bars_fraction": fraction_pair(span_bars),
            "span_is_whole_nominal_bars": span_bars.denominator == 1,
            "uses_default_signature": event.track == -1,
        })
    return records


def late_pattern_audit(notes: list[Note], ppq: int, start: int, end: int) -> dict:
    """Audit an explicitly selected passage, without learning its alignment.

    The defaults locate the previously inspected eight 12-eighth cycles.
    Pitch numbers are retained; no General MIDI kit identity is imposed.
    """
    period = 6 * ppq
    if start < 0 or end <= start or (end - start) % period:
        raise ValueError("Pattern interval must contain whole 12-eighth cycles")
    selected = [n for n in notes if start <= n.on_tick < end]
    drums = [n for n in selected if n.channel == 9]
    cycles = []
    for i in range((end - start) // period):
        origin = start + i * period
        ns = [n for n in drums if origin <= n.on_tick < origin + period]
        by_pitch: dict[int, set[Fraction]] = defaultdict(set)
        for note in ns:
            by_pitch[note.pitch].add(Fraction(2 * (note.on_tick - origin), ppq))
        cycles.append({
            "cycle": i, "start_tick": origin, "drum_note_count": len(ns),
            "pitch_45_eighth_offsets": [fraction_pair(x) for x in sorted(by_pitch[45])],
            "pitch_35_eighth_offsets": [fraction_pair(x) for x in sorted(by_pitch[35])],
            "eighth_grid_drum_offsets": sorted({
                int(x) for xs in by_pitch.values() for x in xs if x.denominator == 1
            }),
        })
    positions = sorted({n.on_tick - start for n in drums})
    residuals = []
    for tick in positions:
        nearest = round(Fraction(6 * tick, ppq))
        residuals.append(Fraction(tick) - Fraction(nearest * ppq, 6))
    hist = Counter(str(x) for x in residuals)
    return {
        "selection_kind": "preselected_passage_from_prior_inspection",
        "start_tick": start, "end_tick": end, "period_ticks": period,
        "period_eighths": 12, "cycles": cycles,
        "drum_note_count": len(drums), "unique_drum_onset_count": len(positions),
        "third_eighth_grid": {
            "ideal_tick_spacing_fraction": fraction_pair(Fraction(ppq, 6)),
            "maximum_absolute_tick_residual": float(max(map(abs, residuals), default=0)),
            "tick_residual_histogram": dict(sorted(hist.items())),
            "all_within_one_tick": all(abs(x) <= 1 for x in residuals),
        },
        "interpretation": (
            "Repeated accent offsets and subdivision lattice describe this MIDI; "
            "sequential 5+7 grouping does not imply simultaneous 5:7 clocks."
        ),
    }


def bridge_recurrence_audit(
    notes: list[Note], tempo: TempoMap, end_tick: int, start: int,
    period_eighths: int = 27, main_track: int = 3, extension_eighths: int = 32,
    signatures: list[dict] | None = None,
) -> dict:
    """Count exact copies of a selected track's initial nonempty pattern.

    Window selection is explicit. Matching uses onset offset, pitch and key
    duration, excluding velocity. Counts stop at the source event timeline;
    incomplete final windows are reported separately. Other tracks' first
    populated cycle supplies their own recurrence template, so their counts
    and octave correspondences are measured rather than supplied.
    """
    if start < 0 or period_eighths <= 0 or extension_eighths <= 0:
        raise ValueError("Nonnegative start and positive bridge lengths required")
    period_fraction = Fraction(tempo.ppq * period_eighths, 2)
    extension_fraction = Fraction(tempo.ppq * extension_eighths, 2)
    if period_fraction.denominator != 1 or extension_fraction.denominator != 1:
        raise ValueError("Selected bridge windows must have integral tick lengths")
    period = int(period_fraction)
    extension = int(extension_fraction)

    def selected(track: int, left: int, right: int) -> list[Note]:
        return sorted((n for n in notes if n.track == track and left <= n.on_tick < right),
                      key=lambda n: (n.on_tick, n.on_event))

    def motif(track: int, left: int, right: int) -> list[tuple[int, int, int | None]]:
        return [(n.on_tick - left, n.pitch,
                 None if n.off_tick is None else n.off_tick - n.on_tick)
                for n in selected(track, left, right)]

    def motif_hash(rows: list[tuple[int, int, int | None]]) -> str:
        return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()

    result = {
        "selection_kind": "explicit_passage_and_period; not_acoustic_alignment",
        "main_track": main_track, "start_tick": start,
        "period_eighths": period_eighths, "period_ticks": period,
        "requested_extension_eighths": extension_eighths,
        "equality_definition": "onset offset, pitch and key duration; velocity excluded",
        "event_timeline_end_tick": end_tick,
    }
    if start >= end_tick:
        return result | {"status": "selection_at_or_after_event_timeline_end",
                         "complete_repeat_count": 0}
    available_windows, tail_ticks = divmod(end_tick - start, period)
    if available_windows == 0:
        return result | {"status": "partial_template_window", "complete_repeat_count": 0,
                         "available_ticks": end_tick - start,
                         "available_note_count": len(selected(main_track, start, end_tick))}
    template = motif(main_track, start, start + period)
    if not template:
        return result | {"status": "empty_template_window", "complete_repeat_count": 0}
    if any(row[2] is None for row in template):
        return result | {"status": "unclosed_note_in_template", "complete_repeat_count": 0}
    repeats = 0
    for cycle in range(available_windows):
        left = start + cycle * period
        if motif(main_track, left, left + period) != template:
            break
        repeats += 1
    repeat_end = start + repeats * period
    next_end = min(repeat_end + period, end_tick)
    next_rows = motif(main_track, repeat_end, next_end)
    comparable_template = [row for row in template if row[0] < next_end - repeat_end]
    difference = None
    for index in range(max(len(comparable_template), len(next_rows))):
        expected = comparable_template[index] if index < len(comparable_template) else None
        observed = next_rows[index] if index < len(next_rows) else None
        if expected != observed:
            if observed is not None:
                offset = observed[0]
            else:
                assert expected is not None
                offset = expected[0]
            difference = {
                "onset_index": index, "tick": repeat_end + offset,
                "offset_eighths_fraction": fraction_pair(Fraction(2 * offset, tempo.ppq)),
                "expected": None if expected is None else list(expected),
                "observed": None if observed is None else list(observed),
            }
            break
    stopping_reason = "changed_complete_window" if repeats < available_windows else (
        "partial_final_window" if tail_ticks else "event_timeline_end")
    main_notes = selected(main_track, start, repeat_end)
    eighth_grid = all(Fraction(2 * (n.on_tick - start), tempo.ppq) == i
                      for i, n in enumerate(main_notes))
    pitch_periods = []
    if eighth_grid:
        pitches = [n.pitch for n in main_notes]
        pitch_periods = [p for p in range(1, min(2 * period_eighths, len(pitches) // 2) + 1)
                        if all(pitches[i] == pitches[i % p] for i in range(len(pitches)))]
    extension_end = min(repeat_end + extension, end_tick)
    extension_complete = extension_end - repeat_end == extension
    extension_rows = motif(main_track, repeat_end, extension_end)
    halves_equal = None
    if extension_complete and extension % 2 == 0 and extension_rows:
        midpoint = repeat_end + extension // 2
        first_half = motif(main_track, repeat_end, midpoint)
        second_half = motif(main_track, midpoint, extension_end)
        halves_equal = bool(first_half) and first_half == second_half
    extension_meters = []
    for interval in signatures or []:
        left = max(repeat_end, interval["tick"])
        right = min(extension_end, interval["end_tick"])
        if right > left:
            extension_meters.append({
                "start_tick": left, "end_tick": right,
                "numerator": interval["numerator"], "denominator": interval["denominator"],
                "span_eighths_fraction": fraction_pair(Fraction(2 * (right - left), tempo.ppq)),
            })
    main_pitches_by_tick: dict[int, set[int]] = defaultdict(set)
    for note in main_notes:
        main_pitches_by_tick[note.on_tick].add(note.pitch)
    track_audits = []
    for track in sorted({n.track for n in notes}):
        patterns = [motif(track, start + i * period, start + (i + 1) * period)
                    for i in range(repeats)]
        first_populated = next((i for i, rows in enumerate(patterns) if rows), None)
        track_notes = selected(track, start, repeat_end)
        matching_cycles = [] if first_populated is None else [
            i for i, rows in enumerate(patterns) if rows == patterns[first_populated]
        ]
        transpositions: set[int] | None = None
        for note in track_notes:
            candidates = {note.pitch - pitch for pitch in main_pitches_by_tick[note.on_tick]}
            transpositions = candidates if transpositions is None else transpositions & candidates
        after = selected(track, extension_end, end_tick + 1)
        entry = track_notes[0] if track_notes else None
        track_audits.append({
            "track": track, "onsets_per_main_cycle": [len(rows) for rows in patterns],
            "first_populated_cycle_zero_based": first_populated,
            "matching_nonempty_cycle_indices": matching_cycles,
            "matching_nonempty_cycle_count": len(matching_cycles),
            "main_region_note_count": len(track_notes),
            "first_onset_tick": None if entry is None else entry.on_tick,
            "first_onset_seconds": None if entry is None else tempo.seconds(entry.on_tick),
            "all_onset_pitch_transpositions_from_main": sorted(transpositions or []),
            "extension_note_count": len(selected(track, repeat_end, extension_end)),
            "first_onset_after_extension_tick": after[0].on_tick if after else None,
        })
    result.update({
        "status": "audited", "complete_repeat_count": repeats,
        "notes_per_repeat": len(template), "normalized_template_sha256": motif_hash(template),
        "start_seconds": tempo.seconds(start), "repeat_end_tick": repeat_end,
        "repeat_end_seconds": tempo.seconds(repeat_end),
        "repeat_span_eighths": repeats * period_eighths,
        "repeat_duration_seconds": tempo.seconds(repeat_end) - tempo.seconds(start),
        "repeat_start_ticks": [start + i * period for i in range(repeats)],
        "stopping_reason": stopping_reason,
        "next_window_complete": next_end - repeat_end == period,
        "next_window_available_ticks": next_end - repeat_end,
        "next_window_first_difference": difference,
        "one_note_per_eighth_through_repeats": eighth_grid,
        "tested_pitch_period_max_eighths": min(2 * period_eighths, len(main_notes) // 2) if eighth_grid else None,
        "matching_pitch_periods_eighths": pitch_periods,
        "extension": {
            "start_tick": repeat_end, "end_tick": extension_end,
            "start_seconds": tempo.seconds(repeat_end), "end_seconds": tempo.seconds(extension_end),
            "complete_requested_span": extension_complete,
            "available_eighths_fraction": fraction_pair(Fraction(2 * (extension_end - repeat_end), tempo.ppq)),
            "note_count": len(extension_rows), "identical_nonempty_halves": halves_equal,
            "signature_interval_spans": extension_meters,
        },
        "tracks": track_audits,
        "scope": (
            "Exact recurrence in this symbolic source. Selected lengths and track are supplied. "
            "No PDF repeat count, audio omission location, or acoustic alignment is inferred here."
        ),
    })
    return result


def extract_reference(
    midi: mido.MidiFile,
    source: Path | None = None,
    pattern_start: int | None = None,
    pattern_end: int | None = None,
    bridge_start: int | None = None,
    bridge_period_eighths: int = 27,
    bridge_track: int = 3,
    bridge_extension_eighths: int = 32,
) -> dict:
    if midi.type not in (0, 1):
        raise ValueError("Only synchronous SMF types 0 and 1 are supported")
    if midi.ticks_per_beat <= 0:
        raise ValueError("SMPTE timing is unsupported")
    tempo_events: list[TempoEvent] = []
    signature_events: list[SignatureEvent] = []
    track_events: list[list[tuple[int, int, mido.Message | mido.MetaMessage]]] = []
    end_tick = 0
    for track_index, track in enumerate(midi.tracks):
        tick = 0
        events = []
        for index, msg in enumerate(track):
            if not isinstance(msg.time, int) or msg.time < 0:
                raise ValueError("SMF delta ticks must be nonnegative integers")
            tick += msg.time
            events.append((tick, index, msg))
            if msg.type == "set_tempo":
                tempo_events.append(TempoEvent(tick, track_index, index, msg.tempo))
            elif msg.type == "time_signature":
                signature_events.append(SignatureEvent(
                    tick, track_index, index, msg.numerator, msg.denominator,
                    msg.clocks_per_click, msg.notated_32nd_notes_per_beat,
                ))
        end_tick = max(end_tick, tick)
        track_events.append(events)
    tempo_events.sort(key=lambda e: (e.tick, e.track, e.event))
    signature_events.sort(key=lambda e: (e.tick, e.track, e.event))
    tempo = TempoMap(midi.ticks_per_beat, tempo_events)
    notes: list[Note] = []
    tracks = []
    unmatched_off = []
    overlapping_onsets = []
    for track_index, events in enumerate(track_events):
        active: dict[tuple[int, int], deque[Note]] = defaultdict(deque)
        programs: dict[int, int] = defaultdict(int)
        program_events = []
        sustain_events = []
        names = []
        channels: set[int] = set()
        track_notes = []
        counts = Counter(msg.type for _, _, msg in events)
        for tick, index, msg in events:
            if msg.type == "track_name":
                names.append({"tick": tick, "event": index, "name": msg.name})
            elif msg.type == "program_change":
                programs[msg.channel] = msg.program
                channels.add(msg.channel)
                program_events.append({
                    "tick": tick, "seconds": tempo.seconds(tick),
                    "event": index, "channel": msg.channel, "program": msg.program,
                })
            elif msg.type == "control_change":
                channels.add(msg.channel)
                if msg.control == 64:
                    sustain_events.append({
                        "tick": tick, "event": index,
                        "channel": msg.channel, "value": msg.value,
                    })
            elif msg.type in ("note_on", "note_off"):
                channels.add(msg.channel)
                key = (msg.channel, msg.note)
                if msg.type == "note_on" and msg.velocity > 0:
                    if active[key]:
                        overlapping_onsets.append({
                            "track": track_index, "channel": msg.channel,
                            "pitch": msg.note, "tick": tick,
                            "previous_unreleased_count": len(active[key]),
                        })
                    note = Note(track_index, msg.channel, msg.note, msg.velocity,
                                programs[msg.channel], tick, index,
                                on_seconds=tempo.seconds(tick))
                    active[key].append(note)
                    track_notes.append(note)
                elif active[key]:
                    note = active[key].popleft()
                    note.off_tick = tick
                    note.off_event = index
                    note.off_kind = msg.type
                    note.release_velocity = msg.velocity
                    note.off_seconds = tempo.seconds(tick)
                else:
                    unmatched_off.append({
                        "track": track_index, "channel": msg.channel,
                        "pitch": msg.note, "tick": tick, "event": index,
                        "kind": msg.type,
                    })
        notes.extend(track_notes)
        pitch_counts = Counter(n.pitch for n in track_notes)
        velocities = sorted({n.velocity for n in track_notes})
        tracks.append({
            "index": track_index, "names": names,
            "name": names[0]["name"] if names else "",
            "event_count": len(events), "event_type_counts": dict(sorted(counts.items())),
            "end_tick": events[-1][0] if events else 0,
            "channels": sorted(channels), "program_changes": program_events,
            "sustain_changes": sustain_events,
            "note_count": len(track_notes),
            "closed_note_count": sum(n.off_tick is not None for n in track_notes),
            "first_on_tick": min((n.on_tick for n in track_notes), default=None),
            "last_on_tick": max((n.on_tick for n in track_notes), default=None),
            "pitch_counts": {str(k): v for k, v in sorted(pitch_counts.items())},
            "velocity_count": len(velocities),
            "velocity_min": min(velocities, default=None),
            "velocity_max": max(velocities, default=None),
        })
    notes.sort(key=lambda n: (n.on_tick, n.track, n.on_event))
    unmatched_on = [asdict(n) for n in notes if n.off_tick is None]
    note_channel_tracks: dict[int, set[int]] = defaultdict(set)
    for note in notes:
        note_channel_tracks[note.channel].add(note.track)
    shared_note_channels = {
        str(channel): sorted(indices) for channel, indices in note_channel_tracks.items()
        if len(indices) > 1
    }
    cross_track_program_channels = sorted({
        event["channel"] for track in tracks for event in track["program_changes"]
        if note_channel_tracks[event["channel"]] - {track["index"]}
    })
    result = {
        "schema": "schism-symbolic-reference/1",
        "source": None if source is None else {
            "file_name": source.name, "bytes": source.stat().st_size,
            "sha256": sha256(source),
        },
        "environment": {
            "python": platform.python_version(), "mido": importlib.metadata.version("mido"),
        },
        "format": midi.type, "ticks_per_quarter": midi.ticks_per_beat,
        "end_tick": end_tick, "duration_seconds": tempo.seconds(end_tick),
        "duration_seconds_fraction": fraction_pair(tempo.exact_seconds(end_tick)),
        "metadata_order_convention": "tick_then_track_index_then_event_index; final_at_tick_wins",
        "tempos_raw": [asdict(e) | {"seconds": tempo.seconds(e.tick)} for e in tempo_events],
        "tempo_segments": [{
            "tick": s.tick, "microseconds_per_quarter": s.microseconds_per_quarter,
            "seconds": float(s.seconds), "seconds_fraction": fraction_pair(s.seconds),
        } for s in tempo.segments],
        "tempo_collisions": collision_records(tempo_events),
        "signatures_raw": [asdict(e) | {"seconds": tempo.seconds(e.tick)} for e in signature_events],
        "signature_collisions": collision_records(signature_events),
        "meter_intervals": meter_intervals(signature_events, end_tick, tempo),
        "tracks": tracks, "note_count": len(notes), "notes": [asdict(n) for n in notes],
        "pairing": {
            "policy": "FIFO per (track, channel, pitch); same-track overlapping pitches ambiguous",
            "note_duration_semantics": "key on to matching key off; sustain and acoustic decay not modeled",
            "unmatched_note_offs": unmatched_off,
            "unmatched_note_ons": unmatched_on,
            "overlapping_same_pitch_onsets": overlapping_onsets,
            "channels_with_notes_in_multiple_tracks": shared_note_channels,
            "cross_track_program_channels": cross_track_program_channels,
            "cross_track_semantics": (
                "Note pairing and program state use each track separately. "
                "Channels shared across tracks require a separate MIDI playback-state audit."
            ),
        },
    }
    if (pattern_start is None) != (pattern_end is None):
        raise ValueError("Provide both pattern bounds or neither")
    if pattern_start is not None and pattern_end is not None:
        if pattern_end > end_tick:
            raise ValueError("Pattern interval exceeds the MIDI event timeline")
        result["late_pattern_audit"] = late_pattern_audit(
            notes, midi.ticks_per_beat, pattern_start, pattern_end,
        )
    if bridge_start is not None:
        result["bridge_recurrence_audit"] = bridge_recurrence_audit(
            notes, tempo, end_tick, bridge_start, bridge_period_eighths,
            bridge_track, bridge_extension_eighths, result["meter_intervals"],
        )
    return result


def compact_summary(reference: dict) -> dict:
    summary = {key: reference[key] for key in (
        "schema", "source", "environment", "format", "ticks_per_quarter",
        "end_tick", "duration_seconds", "duration_seconds_fraction",
        "metadata_order_convention", "tempos_raw", "tempo_segments",
        "tempo_collisions", "signature_collisions", "note_count",
    )}
    summary["schema"] = "schism-symbolic-summary/1"
    summary["raw_signature_event_count"] = len(reference["signatures_raw"])
    summary["effective_signature_interval_count"] = len(reference["meter_intervals"])
    summary["nonintegral_meter_spans"] = [
        interval for interval in reference["meter_intervals"]
        if not interval["span_is_whole_nominal_bars"]
    ]
    summary["tracks"] = reference["tracks"]
    summary["pairing"] = {
        "policy": reference["pairing"]["policy"],
        "note_duration_semantics": reference["pairing"]["note_duration_semantics"],
        "unmatched_note_off_count": len(reference["pairing"]["unmatched_note_offs"]),
        "unmatched_note_on_count": len(reference["pairing"]["unmatched_note_ons"]),
        "overlapping_same_pitch_onset_count": len(reference["pairing"]["overlapping_same_pitch_onsets"]),
        "channels_with_notes_in_multiple_tracks": reference["pairing"]["channels_with_notes_in_multiple_tracks"],
        "cross_track_program_channels": reference["pairing"]["cross_track_program_channels"],
        "cross_track_semantics": reference["pairing"]["cross_track_semantics"],
    }
    if "late_pattern_audit" in reference:
        audit = reference["late_pattern_audit"]
        patterns = {tuple(tuple(p) for p in c["pitch_45_eighth_offsets"])
                    for c in audit["cycles"]}
        summary["late_pattern_audit"] = {
            key: audit[key] for key in (
                "selection_kind", "start_tick", "end_tick", "period_ticks",
                "period_eighths", "drum_note_count", "unique_drum_onset_count",
                "third_eighth_grid", "interpretation",
            )
        }
        summary["late_pattern_audit"].update({
            "cycle_count": len(audit["cycles"]),
            "drum_notes_per_cycle": [c["drum_note_count"] for c in audit["cycles"]],
            "pitch_45_distinct_patterns": [list(p) for p in sorted(patterns)],
            "pitch_35_onsets_per_cycle": [len(c["pitch_35_eighth_offsets"]) for c in audit["cycles"]],
        })
    if "bridge_recurrence_audit" in reference:
        summary["bridge_recurrence_audit"] = reference["bridge_recurrence_audit"]
    summary["scope"] = (
        "Source-specific symbolic reference. No audio alignment, human annotation, "
        "runtime feature extraction or meter-accuracy claim is supplied by this export."
    )
    return summary


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--pattern-start", type=int)
    parser.add_argument("--pattern-end", type=int)
    parser.add_argument("--bridge-start", type=int)
    parser.add_argument("--bridge-period-eighths", type=int, default=27)
    parser.add_argument("--bridge-track", type=int, default=3)
    parser.add_argument("--bridge-extension-eighths", type=int, default=32)
    args = parser.parse_args()
    output_paths = [args.output] + ([args.summary] if args.summary else [])
    if len({p.resolve() for p in [args.midi, *output_paths]}) != 1 + len(output_paths):
        parser.error("Input MIDI, detailed output and summary must be distinct paths")
    reference = extract_reference(mido.MidiFile(args.midi), args.midi,
                                  args.pattern_start, args.pattern_end,
                                  args.bridge_start, args.bridge_period_eighths,
                                  args.bridge_track, args.bridge_extension_eighths)
    reference["extractor_sha256"] = sha256(Path(__file__))
    write_json(args.output, reference)
    if args.summary:
        summary = compact_summary(reference)
        summary["extractor_sha256"] = reference["extractor_sha256"]
        summary["detail_sha256"] = sha256(args.output)
        write_json(args.summary, summary)
    print(json.dumps({
        "output": str(args.output.resolve()), "notes": reference["note_count"],
        "duration_seconds": reference["duration_seconds"],
        "summary": str(args.summary.resolve()) if args.summary else None,
    }))


if __name__ == "__main__":
    main()
