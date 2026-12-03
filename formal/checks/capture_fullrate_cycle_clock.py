"""Capture full-rate canonical Rust observations from a local stereo recording.

Requires the compiled runtime_core wheel and ffmpeg/ffprobe. Audio and decoded
PCM remain local. Output is a gzip JSONL numerical replay (not a waveform).
"""
import argparse
import array
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import runtime_core as rc

MODE_KEYS = ["id", "frequencyHz", "phase", "confidence", "missingObservations",
             "frequencySlope", "frequencyUncertainty", "strength", "channelSupport", "age"]
RELATION_KEYS = ["iId", "jId", "m", "n", "freqResidual", "generalizedPhase", "phaseStability"]
CHANNELS = ["onset", "flux", "energy"]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture(source, output, wheel=None, block_frames=4096):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels", "-of", "json", str(source)
    ]))
    stream = probe["streams"][0]
    rate = int(stream["sample_rate"])
    if stream["channels"] != 2 or not 0 < block_frames <= rate:
        raise ValueError("expected stereo audio and a valid source block size")
    with tempfile.TemporaryDirectory() as td:
        pcm = Path(td) / "source.f32le"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source),
                        "-map", "0:a:0", "-af", "pan=mono|c0=0.5*c0+0.5*c1",
                        "-c:a", "pcm_f32le", "-f", "f32le", str(pcm)], check=True)
        header = {
            "schema": "fullrate-cycle-clock/1", "source_sha256": sha256(source),
            "pcm_sha256": sha256(pcm), "native_sample_rate": rate,
            "source_frames": pcm.stat().st_size // 4, "source_block_frames": block_frames,
            "cycle_bank_version": rc.CYCLE_BANK_VERSION, "feature_version": rc.FEATURE_VERSION,
            "analysis_pipeline_version": rc.ANALYSIS_PIPELINE_VERSION,
            "wheel_sha256": sha256(wheel) if wheel else None,
            "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
            "canonical_sample_rate": 48000, "canonical_hop_length": 1024,
            "columns": ["sample", "epoch", "channels", "modes", "relations"],
            "channel_columns": CHANNELS, "mode_columns": MODE_KEYS,
            "relation_columns": RELATION_KEYS,
        }
        if pcm.stat().st_size % 4:
            raise ValueError("partial float in PCM")
        if header["cycle_bank_version"] != "cycle-bank/3":
            raise ValueError("this replay targets CycleBank v3; record a new protocol for other versions")
        tb, bank = rc.AnalysisTimebase(), rc.CycleBank()
        tick_count, previous_sample = 0, None
        temp_output = Path(str(output) + ".tmp")
        with open(temp_output, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as out:
            def emit(row):
                out.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())

            def consume(ticks):
                nonlocal tick_count, previous_sample
                for tick in ticks:
                    sample = tick["sampleIndex"]
                    if previous_sample is not None and sample - previous_sample != 1024:
                        raise ValueError("noncanonical tick sequence")
                    previous_sample = sample
                    ch = dict(rc.cycle_observation_channels_from_tick(tick))
                    bank.observe_tick(tick)
                    emit([sample, tick["streamEpoch"], [ch[k] for k in CHANNELS],
                          [[m[k] for k in MODE_KEYS] for m in bank.modes_as_dicts()],
                          [[r[k] for k in RELATION_KEYS] for r in bank.latest_relations()]])
                    tick_count += 1

            emit(header)
            offset = 0
            with open(pcm, "rb") as f:
                while block := f.read(4 * block_frames):
                    values = array.array("f")
                    values.frombytes(block)
                    if sys.byteorder != "little":
                        values.byteswap()
                    consume(tb.ingest(values.tolist(), rate, offset))
                    offset += len(values)
            consume(tb.flush())
            if offset != header["source_frames"] or not tick_count:
                raise ValueError("incomplete replay")
            emit({"tick_count": tick_count, "last_sample": previous_sample})
        os.replace(temp_output, output)
    return {**header, "tick_count": tick_count, "last_sample": previous_sample,
            "trace_sha256": sha256(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wheel", type=Path, help="installed wheel file, for provenance")
    parser.add_argument("--block-frames", type=int, default=4096)
    args = parser.parse_args()
    print(json.dumps(capture(args.source, args.output, args.wheel, args.block_frames), indent=2))
