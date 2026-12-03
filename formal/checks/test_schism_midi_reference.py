#!/usr/bin/env python3
"""Boundary tests for the standalone symbolic reference, not meter accuracy."""
from __future__ import annotations

from fractions import Fraction
from io import BytesIO
import unittest

import mido

from build_schism_midi_reference import (
    Note, TempoEvent, TempoMap, bridge_recurrence_audit, extract_reference, late_pattern_audit,
)


def round_trip(midi: mido.MidiFile) -> mido.MidiFile:
    data = BytesIO()
    midi.save(file=data)
    data.seek(0)
    return mido.MidiFile(file=data)


class TempoTests(unittest.TestCase):
    def test_exact_integration_and_same_tick_final_event(self) -> None:
        tempo = TempoMap(480, [
            TempoEvent(480, 0, 2, 750000), TempoEvent(0, 0, 0, 500000),
            TempoEvent(480, 0, 1, 250000),
        ])
        self.assertEqual(tempo.exact_seconds(479), Fraction(479, 960))
        self.assertEqual(tempo.exact_seconds(480), Fraction(1, 2))
        self.assertEqual(tempo.exact_seconds(960), Fraction(5, 4))
        self.assertEqual(len(tempo.segments), 2)
        self.assertEqual(tempo.segments[1].microseconds_per_quarter, 750000)

    def test_noninteger_microseconds_preserved(self) -> None:
        tempo = TempoMap(256, [
            TempoEvent(0, 0, 0, 600000), TempoEvent(5175, 0, 1, 552995),
        ])
        expected = Fraction(5175 * 600000 + (177781 - 5175) * 552995, 256_000_000)
        self.assertEqual(tempo.exact_seconds(177781), expected)

    def test_defaults_and_rejections(self) -> None:
        self.assertEqual(TempoMap(480, []).exact_seconds(480), Fraction(1, 2))
        for ppq, events in [
            (0, []), (-24, []), (480, [TempoEvent(-1, 0, 0, 500000)]),
            (480, [TempoEvent(0, 0, 0, 0)]),
        ]:
            with self.assertRaises(ValueError):
                TempoMap(ppq, events)
        with self.assertRaises(ValueError):
            TempoMap(480, []).exact_seconds(-1)


class ExtractionTests(unittest.TestCase):
    def test_metadata_collisions_preserved_without_extra_bars(self) -> None:
        midi = mido.MidiFile(type=1, ticks_per_beat=256)
        conductor = mido.MidiTrack([
            mido.MetaMessage("time_signature", numerator=4, denominator=4),
            mido.MetaMessage("time_signature", numerator=3, denominator=8),
            mido.MetaMessage("set_tempo", tempo=600000),
            mido.MetaMessage("set_tempo", tempo=500000),
            mido.MetaMessage("end_of_track", time=1536),
        ])
        midi.tracks.append(conductor)
        result = extract_reference(round_trip(midi))
        self.assertEqual(len(result["signatures_raw"]), 2)
        self.assertEqual(len(result["signature_collisions"]), 1)
        self.assertEqual(len(result["meter_intervals"]), 1)
        interval = result["meter_intervals"][0]
        self.assertEqual((interval["numerator"], interval["denominator"]), (3, 8))
        self.assertEqual(interval["span_nominal_bars_fraction"], [4, 1])
        self.assertEqual(result["duration_seconds"], 3.0)
        self.assertEqual(len(result["tempo_collisions"]), 1)

    def test_notes_across_tempo_boundary_and_zero_velocity_release(self) -> None:
        midi = mido.MidiFile(type=1, ticks_per_beat=480)
        midi.tracks.append(mido.MidiTrack([
            mido.MetaMessage("set_tempo", tempo=500000),
            mido.MetaMessage("set_tempo", tempo=1000000, time=480),
        ]))
        midi.tracks.append(mido.MidiTrack([
            mido.MetaMessage("track_name", name="fixture"),
            mido.Message("program_change", channel=2, program=33),
            mido.Message("note_on", channel=2, note=40, velocity=91, time=240),
            mido.Message("note_on", channel=2, note=40, velocity=0, time=480),
        ]))
        result = extract_reference(round_trip(midi))
        note = result["notes"][0]
        self.assertEqual(note["on_tick"], 240)
        self.assertEqual(note["off_tick"], 720)
        self.assertEqual(note["on_seconds"], .25)
        self.assertEqual(note["off_seconds"], 1.0)
        self.assertEqual(note["program"], 33)
        self.assertEqual(note["off_kind"], "note_on")
        self.assertEqual(result["pairing"]["unmatched_note_offs"], [])
        self.assertEqual(result["pairing"]["unmatched_note_ons"], [])

    def test_pairing_does_not_conflate_channels_tracks_or_overlaps(self) -> None:
        midi = mido.MidiFile(type=1, ticks_per_beat=480)
        midi.tracks.append(mido.MidiTrack([
            mido.Message("note_on", channel=0, note=60, velocity=10),
            mido.Message("note_on", channel=1, note=60, velocity=20, time=10),
            mido.Message("note_on", channel=0, note=60, velocity=30, time=10),
            mido.Message("note_off", channel=0, note=60, velocity=4, time=10),
            mido.Message("note_on", channel=0, note=60, velocity=0, time=10),
            mido.Message("note_off", channel=0, note=61, velocity=4, time=10),
        ]))
        midi.tracks.append(mido.MidiTrack([
            mido.Message("note_on", channel=0, note=60, velocity=40),
            mido.Message("note_off", channel=0, note=60, velocity=0, time=9),
        ]))
        result = extract_reference(round_trip(midi))
        notes = {(n["track"], n["velocity"]): n for n in result["notes"]}
        self.assertEqual(notes[(0, 10)]["off_tick"], 30)
        self.assertEqual(notes[(0, 30)]["off_tick"], 40)
        self.assertEqual(notes[(1, 40)]["off_tick"], 9)
        self.assertIsNone(notes[(0, 20)]["off_tick"])
        self.assertEqual(len(result["pairing"]["unmatched_note_ons"]), 1)
        self.assertEqual(len(result["pairing"]["unmatched_note_offs"]), 1)
        self.assertEqual(len(result["pairing"]["overlapping_same_pitch_onsets"]), 1)

    def test_same_tick_zero_length_is_not_dropped(self) -> None:
        midi = mido.MidiFile(type=0, ticks_per_beat=480)
        midi.tracks.append(mido.MidiTrack([
            mido.Message("note_on", note=60, velocity=1),
            mido.Message("note_off", note=60),
        ]))
        result = extract_reference(round_trip(midi))
        self.assertEqual(result["note_count"], 1)
        self.assertEqual(result["notes"][0]["off_tick"], 0)

    def test_asynchronous_and_smpte_files_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_reference(mido.MidiFile(type=2, ticks_per_beat=480))
        with self.assertRaises(ValueError):
            extract_reference(mido.MidiFile(type=1, ticks_per_beat=-6360))

    def test_malformed_delta_or_truncated_file_rejected(self) -> None:
        midi = mido.MidiFile(type=0, ticks_per_beat=480)
        midi.tracks.append(mido.MidiTrack([
            mido.Message("note_on", note=60, velocity=1, time=-1),
        ]))
        with self.assertRaises(ValueError):
            extract_reference(midi)
        with self.assertRaises((EOFError, OSError, ValueError)):
            mido.MidiFile(file=BytesIO(b"MThd\x00\x00\x00\x06\x00"))


class PatternTests(unittest.TestCase):
    def test_quantized_triplets_are_not_declared_timing_drift(self) -> None:
        notes = [Note(1, 9, 35, 70, 0, tick, i)
                 for i, tick in enumerate([0, 42, 85, 128])]
        audit = late_pattern_audit(notes, 256, 0, 1536)
        self.assertTrue(audit["third_eighth_grid"]["all_within_one_tick"])
        self.assertAlmostEqual(audit["third_eighth_grid"]["maximum_absolute_tick_residual"], 2 / 3)
        self.assertEqual(audit["third_eighth_grid"]["tick_residual_histogram"],
                         {"-1/3": 1, "-2/3": 1, "0": 2})
        with self.assertRaises(ValueError):
            late_pattern_audit(notes, 256, 0, 1535)

    def test_exact_repeats_changed_extension_and_measured_secondary_entry(self) -> None:
        notes = []
        main_pitches = [60, 62, 60, 64, 65, 62]
        for cycle in range(3):
            for slot, pitch in enumerate(main_pitches):
                tick = cycle * 36 + slot * 6
                notes.append(Note(3, 0, pitch, 80 + cycle, 0, tick, len(notes), off_tick=tick + 5))
        for slot, pitch in enumerate([60, 67, 60, 69] * 2):
            tick = 108 + slot * 6
            notes.append(Note(3, 0, pitch, 90, 0, tick, len(notes), off_tick=tick + 5))
        for cycle in [1, 2]:
            for slot, pitch in [(0, 72), (3, 76)]:
                tick = cycle * 36 + slot * 6
                notes.append(Note(7, 1, pitch, 90, 0, tick, len(notes), off_tick=tick + 5))
        tempo = TempoMap(12, [])
        audit = bridge_recurrence_audit(notes, tempo, 156, 0, 6, 3, 8)
        self.assertEqual(audit["status"], "audited")
        self.assertEqual(audit["complete_repeat_count"], 3)
        self.assertEqual(audit["repeat_end_tick"], 108)
        self.assertEqual(audit["stopping_reason"], "changed_complete_window")
        self.assertEqual(audit["matching_pitch_periods_eighths"], [6])
        self.assertEqual(audit["next_window_first_difference"]["tick"], 114)
        self.assertTrue(audit["extension"]["identical_nonempty_halves"])
        side = next(track for track in audit["tracks"] if track["track"] == 7)
        self.assertEqual(side["onsets_per_main_cycle"], [0, 2, 2])
        self.assertEqual(side["matching_nonempty_cycle_count"], 2)
        self.assertEqual(side["matching_nonempty_cycle_indices"], [1, 2])
        self.assertEqual(side["all_onset_pitch_transpositions_from_main"], [12])
        # Empty patterns must not be counted forever; a short first window is
        # not credited as a complete copy merely because its prefix matches.
        self.assertEqual(bridge_recurrence_audit([], tempo, 156, 0, 6, 3, 8)["status"],
                         "empty_template_window")
        self.assertEqual(bridge_recurrence_audit(notes, tempo, 30, 0, 6, 3, 8)["status"],
                         "partial_template_window")
        partial = bridge_recurrence_audit(notes, tempo, 110, 0, 6, 3, 8)
        self.assertEqual(partial["complete_repeat_count"], 3)
        self.assertEqual(partial["stopping_reason"], "partial_final_window")
        self.assertFalse(partial["extension"]["complete_requested_span"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
