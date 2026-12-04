"""Retain native AnalysisTimebase band evidence for the supplied Schism recording.

Offline capture only. Rust owns resampling, feature extraction and timestamping.
No source audio, decoded PCM, band differentiation or musical labels are written
into the numerical artifact. The exact previous wheel and trace are required.
"""
from __future__ import annotations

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
from typing import TypeAlias
import zipfile

import numpy as np
from numpy.typing import NDArray

JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)
NativeRecord: TypeAlias = dict[str, int | float | list[float]]
FloatArray: TypeAlias = NDArray[np.float64]

EXPECTED_SOURCE = "8dd5e6c33a76654cfafca1fb277f8a8a0f4de64ac4171d647bd58009037e181e"
EXPECTED_PCM = "48028c516379dc86736a43b6eb18aee80832919c47c721f3c92161dd8a486473"
EXPECTED_WHEEL = "5aaec961a0bbc08b789d35bd085b92555c18333221842192387424d3d49ef021"
EXPECTED_TRACE = "fd4a1779f34ec07e620325212586d9c73d1dd3b0db68172a435d80fa3ec075c5"
NATIVE_COMMIT = "4c6d250a7ed3ee03d9791ddbc0e6ddebd145ce64"
FEATURE_SOURCE_BLOB = "b4e1bae5086e6e82659dcb0f97f4cb2d2ab52bca"
TIMEBASE_SOURCE_BLOB = "a332dce40fcc3fd08fab0e4ae5521f265ee8adf7"
BINDING_SOURCE_BLOB = "47c43bd3e1f9043f27520a30a16210fd3e39e9de"
CHANNEL_COLUMNS = ["onset", "flux", "energy"]
FEATURE_COLUMNS = ["centroid", "flux", "energy", "zcr", "onset", "rolloff"]
# These are documentation of the pinned native source, never an extractor here.
BAND_EDGES_HZ = [60., 180., 360., 720., 1440., 2880., 5760.]
SCHEMA = "schism-native-band-evidence/1"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_hash(path: Path, expected: str, label: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, received {actual}")


def vector(record: NativeRecord, key: str, length: int) -> list[float]:
    values = record[key]
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"Native {key} must contain {length} values")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Native {key} contains a non-finite value")
    return values


def integer(record: NativeRecord, key: str) -> int:
    value = record[key]
    if type(value) is not int:
        raise ValueError(f"Native {key} must be an integer")
    return value


def scalar(record: NativeRecord, key: str) -> float:
    value = record[key]
    if not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"Native {key} must be a finite number")
    return float(value)


def verify_native_install(wheel: Path) -> dict[str, JsonValue]:
    """Verify loaded package bytes against every package member in the wheel."""
    import runtime_core as rc

    require_hash(wheel, EXPECTED_WHEEL, "Native wheel")
    package_path = Path(rc.__file__).resolve()
    site_root = package_path.parent.parent
    members: dict[str, JsonValue] = {}
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if not name.startswith("runtime_core/") or name.endswith("/"):
                continue
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe package member in native wheel")
            installed_path = site_root / relative
            expected = hashlib.sha256(archive.read(name)).hexdigest()
            if not installed_path.is_file() or sha256(installed_path) != expected:
                raise ValueError(f"Loaded native package does not match wheel member {name}")
            members[name] = expected
    if not any(name.endswith(".so") for name in members):
        raise ValueError("Pinned wheel has no verified native shared library")
    versions = (rc.CYCLE_BANK_VERSION, rc.FEATURE_VERSION, rc.ANALYSIS_PIPELINE_VERSION)
    if versions != ("cycle-bank/3", "features/2", "analysis/1"):
        raise ValueError(f"Unexpected native versions: {versions!r}")
    return {
        "wheel_file": wheel.name,
        "wheel_sha256": EXPECTED_WHEEL,
        "package_members_sha256": members,
        "native_source_commit": NATIVE_COMMIT,
        "source_git_blobs": {
            "runtime-core/src/features.rs": FEATURE_SOURCE_BLOB,
            "runtime-core/src/timebase.rs": TIMEBASE_SOURCE_BLOB,
            "runtime-core/src/pybindings.rs": BINDING_SOURCE_BLOB,
        },
        "cycle_bank_version": rc.CYCLE_BANK_VERSION,
        "feature_version": rc.FEATURE_VERSION,
        "analysis_pipeline_version": rc.ANALYSIS_PIPELINE_VERSION,
        "canonical_sample_rate": rc.SAMPLE_RATE,
        "canonical_hop_length": rc.HOP_LENGTH,
        "n_fft": rc.N_FFT,
        "feature_window_frames": rc.WINDOW_FRAMES,
        "feature_columns": FEATURE_COLUMNS,
        "feature_flatten_order": "frame-major, oldest to newest frame; six feature columns per frame",
        "extractor_defaults": {
            "include_delta": False, "include_delta_delta": False,
            "feature_mean": None, "feature_std": None,
        },
    }


def native_prefix_records(pcm: Path, rate: int, frames: int, block: int) -> list[NativeRecord]:
    import runtime_core as rc

    timebase = rc.AnalysisTimebase()
    records: list[NativeRecord] = []
    offset = 0
    with pcm.open("rb") as stream:
        while offset < frames:
            data = stream.read(4 * min(block, frames - offset))
            if not data:
                raise ValueError("PCM ended before the requested prefix")
            samples = array.array("f")
            samples.frombytes(data)
            if sys.byteorder != "little":
                samples.byteswap()
            records.extend(timebase.ingest(samples.tolist(), rate, offset))
            offset += len(samples)
    records.extend(timebase.flush())
    return records


def capture(
    source: Path, output: Path, wheel: Path, prior_trace: Path,
    pcm_path: Path | None = None, block_frames: int = 4096,
) -> dict[str, JsonValue]:
    import runtime_core as rc

    require_hash(source, EXPECTED_SOURCE, "Source recording")
    require_hash(prior_trace, EXPECTED_TRACE, "Prior full-rate trace")
    native = verify_native_install(wheel)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=sample_rate,channels", "-of", "json", str(source),
    ]))
    source_stream = probe["streams"][0]
    source_rate = int(source_stream["sample_rate"])
    if source_stream["channels"] != 2 or source_rate != 44100:
        raise ValueError("This capture requires the prior 44.1 kHz stereo source")
    if not 0 < block_frames <= source_rate:
        raise ValueError("Source block size must be between one frame and one second")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        pcm = pcm_path if pcm_path is not None else Path(temporary) / "source.f32le"
        if pcm_path is None:
            subprocess.run([
                "ffmpeg", "-v", "error", "-y", "-i", str(source), "-map", "0:a:0",
                "-af", "pan=mono|c0=0.5*c0+0.5*c1", "-c:a", "pcm_f32le",
                "-f", "f32le", str(pcm),
            ], check=True)
        require_hash(pcm, EXPECTED_PCM, "Decoded mono PCM")
        if pcm.stat().st_size % 4:
            raise ValueError("Partial float in decoded PCM")
        source_frames = pcm.stat().st_size // 4
        indices: list[int] = []
        epochs: list[int] = []
        times: list[float] = []
        deltas: list[float] = []
        band_rows: list[list[float]] = []
        chroma_rows: list[list[float]] = []
        feature_rows: list[list[float]] = []
        channel_rows: list[list[float]] = []
        timebase = rc.AnalysisTimebase()
        expected_features = rc.WINDOW_FRAMES * len(FEATURE_COLUMNS)
        previous_sample = 0
        with gzip.open(prior_trace, "rt") as reference:
            header = json.loads(reference.readline())
            if header["source_sha256"] != EXPECTED_SOURCE or header["pcm_sha256"] != EXPECTED_PCM:
                raise ValueError("Prior trace provenance does not match the capture")
            if header["channel_columns"] != CHANNEL_COLUMNS:
                raise ValueError("Prior trace channel schema mismatch")

            def consume(ticks: list[NativeRecord]) -> None:
                nonlocal previous_sample
                for tick in ticks:
                    sample = integer(tick, "sampleIndex")
                    epoch = integer(tick, "streamEpoch")
                    tick_time = scalar(tick, "timeSeconds")
                    tick_dt = scalar(tick, "dtSeconds")
                    if sample - previous_sample != rc.HOP_LENGTH:
                        raise ValueError("Noncanonical native sample sequence")
                    if tick_time != sample / rc.SAMPLE_RATE or tick_dt != rc.HOP_LENGTH / rc.SAMPLE_RATE:
                        raise ValueError("Native timestamp does not match its canonical sample identity")
                    previous_sample = sample
                    bands = vector(tick, "bandEnvelopes", 6)
                    chroma = vector(tick, "repriseChroma", 12)
                    features = vector(tick, "features", expected_features)
                    canonical_channels = dict(rc.cycle_observation_channels_from_tick(tick))
                    channels = [canonical_channels[name] for name in CHANNEL_COLUMNS]
                    # Compare every scalar evidence row, without replaying or altering
                    # the old CycleBank modes or reading a feature slot in Python.
                    prior = json.loads(reference.readline())
                    if not isinstance(prior, list) or prior[0] != sample or prior[1] != epoch:
                        raise ValueError("Native tick identity differs from the prior trace")
                    if prior[2] != channels:
                        raise ValueError(f"Native scalar evidence differs from prior trace at {sample}")
                    indices.append(sample)
                    epochs.append(epoch)
                    times.append(tick_time)
                    deltas.append(tick_dt)
                    band_rows.append(bands)
                    chroma_rows.append(chroma)
                    feature_rows.append(features)
                    channel_rows.append(channels)
                    if len(indices) % 4096 == 0:
                        print(f"Captured {len(indices)} native rows through {tick_time:.3f} s", file=sys.stderr)

            offset = 0
            with pcm.open("rb") as stream:
                while data := stream.read(4 * block_frames):
                    samples = array.array("f")
                    samples.frombytes(data)
                    if sys.byteorder != "little":
                        samples.byteswap()
                    consume(timebase.ingest(samples.tolist(), source_rate, offset))
                    offset += len(samples)
            consume(timebase.flush())
            trailer = json.loads(reference.readline())
            if trailer != {"tick_count": len(indices), "last_sample": previous_sample}:
                raise ValueError("Prior trace trailer does not match capture length")
            if reference.read().strip():
                raise ValueError("Unexpected content after prior trace trailer")
            if offset != source_frames or not indices:
                raise ValueError("Incomplete native capture")

        # Concrete binding/cadence check on actual source PCM. End flushing can
        # expose a final interpolated sample, so full-stream comparison excludes
        # the final prefix tick. Both prefix captures are compared in full.
        prefix_frames = min(20 * source_rate, source_frames)
        prefix_standard = native_prefix_records(pcm, source_rate, prefix_frames, block_frames)
        prefix_alternate = native_prefix_records(pcm, source_rate, prefix_frames, 257)
        if prefix_standard != prefix_alternate:
            raise ValueError("Native prefix records depend on source block cadence")
        prefix_checked = 0
        for i, tick in enumerate(prefix_standard[:-1]):
            if (
                integer(tick, "sampleIndex") != indices[i]
                or vector(tick, "bandEnvelopes", 6) != band_rows[i]
                or vector(tick, "repriseChroma", 12) != chroma_rows[i]
                or vector(tick, "features", expected_features) != feature_rows[i]
            ):
                raise ValueError("Native prefix evidence differs from full-stream capture")
            prefix_checked += 1
        diagnostics = timebase.diagnostics()

    arrays = {
        "sample_index": np.asarray(indices, dtype=np.int64),
        "stream_epoch": np.asarray(epochs, dtype=np.int64),
        "time_seconds": np.asarray(times, dtype=np.float64),
        "dt_seconds": np.asarray(deltas, dtype=np.float64),
        "band_envelopes": np.asarray(band_rows, dtype=np.float64),
        "reprise_chroma": np.asarray(chroma_rows, dtype=np.float64),
        "cycle_channels": np.asarray(channel_rows, dtype=np.float64),
        "features": np.asarray(feature_rows, dtype=np.float64),
    }
    full_window_samples = rc.N_FFT + (rc.WINDOW_FRAMES - 1) * rc.HOP_LENGTH
    arrays["full_feature_window_available"] = arrays["sample_index"] >= full_window_samples
    array_manifest: dict[str, JsonValue] = {}
    for name, values in arrays.items():
        array_manifest[name] = {
            "shape": list(values.shape), "dtype": str(values.dtype),
            "data_sha256": hashlib.sha256(values.tobytes(order="C")).hexdigest(),
        }
    with Path(str(output) + ".tmp").open("wb") as stream:
        np.savez_compressed(
            stream, **arrays, schema=np.asarray(SCHEMA),
            source_sha256=np.asarray(EXPECTED_SOURCE), wheel_sha256=np.asarray(EXPECTED_WHEEL),
        )
    os.replace(Path(str(output) + ".tmp"), output)
    manifest: dict[str, JsonValue] = {
        "schema": SCHEMA,
        "source": {"file_name": source.name, "sha256": EXPECTED_SOURCE,
                   "bytes": source.stat().st_size, "sample_rate": source_rate,
                   "channels": 2, "decoded_mono_frames": source_frames,
                   "decoded_mono_sha256": EXPECTED_PCM},
        "native": native,
        "source_block_frames": block_frames,
        "decode": {
            "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
            "filter": "pan=mono|c0=0.5*c0+0.5*c1",
            "format": "float32 little-endian PCM at native sample rate; Rust resamples to canonical rate",
            "reused_verified_pcm": pcm_path is not None,
        },
        "arrays": array_manifest,
        "array_hash_convention": "SHA-256 of NumPy array.tobytes(order='C'); dtype and shape separately recorded",
        "evidence_semantics": {
            "band_edges_hz": BAND_EDGES_HZ,
            "band_edge_convention": "low-inclusive, high-exclusive",
            "band_measurement": "native sqrt(sum newest-frame squared FFT magnitudes in band))/n_fft",
            "band_transform_applied_here": "none; raw native double-precision values retained",
            "per_band_transient_field": "not emitted by this AnalysisTick; no proxy added here",
            "reprise_chroma": "native newest-frame normalized pitch-class magnitudes, columns C through B",
            "cycle_channel_columns": CHANNEL_COLUMNS,
            "features": "full native frame-major window, unchanged; use canonical Rust seam for scalar channels",
            "timestamp": "time_seconds = sample_index / canonical_sample_rate; integer sample_index authoritative",
            "no_future_convention": (
                "Rust anchors each rolling feature window's END to its tick's hop sample. "
                "Samples beyond that boundary in the current transport block are excluded. "
                "Newest 4096-sample FFT frame is causal; no centered offline transform or future smoothing here."
            ),
            "startup": "Native short-prefix FFT zero padding and feature-window frame repetition retained unchanged",
            "full_feature_window_samples": full_window_samples,
        },
        "verification": {
            "prior_trace_sha256": EXPECTED_TRACE,
            "prior_trace_tick_count": len(indices),
            "sample_epoch_and_three_scalar_channels_exactly_equal": True,
            "cyclebank_modes_or_relations_recaptured": False,
            "source_and_pcm_hashes_match_prior": True,
            "prefix_seconds": prefix_frames / source_rate,
            "prefix_native_records_compared_between_chunk_sizes": len(prefix_standard),
            "prefix_chunk_sizes": [block_frames, 257],
            "prefix_chunk_records_exactly_equal": True,
            "prefix_records_exactly_equal_to_full_stream_excluding_last_prefix_tick": prefix_checked,
        },
        "native_timebase_diagnostics": diagnostics,
        "summary": {
            "tick_count": len(indices), "first_sample": indices[0], "last_sample": indices[-1],
            "first_time_seconds": times[0], "last_time_seconds": times[-1],
            "band_min": arrays["band_envelopes"].min(axis=0).tolist(),
            "band_max": arrays["band_envelopes"].max(axis=0).tolist(),
            "band_mean": arrays["band_envelopes"].mean(axis=0).tolist(),
            "onset_flux_identical": bool(np.array_equal(arrays["cycle_channels"][:, 0], arrays["cycle_channels"][:, 1])),
        },
        "output": {"file_name": output.name, "sha256": sha256(output), "bytes": output.stat().st_size},
        "extractor_sha256": sha256(Path(__file__)),
        "environment": {"python": sys.version, "numpy": np.__version__},
    }
    manifest_path = output.with_suffix(".json")
    temporary_manifest = Path(str(manifest_path) + ".tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    os.replace(temporary_manifest, manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="compressed numerical NPZ; manifest shares basename")
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--prior-trace", required=True, type=Path)
    parser.add_argument("--pcm", type=Path, help="optional predecoded mono PCM; exact prior hash required")
    parser.add_argument("--block-frames", type=int, default=4096)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("output must have .npz extension")
    manifest = capture(args.source, args.output, args.wheel, args.prior_trace, args.pcm, args.block_frames)
    print(json.dumps({"output": manifest["output"], "summary": manifest["summary"],
                      "verification": manifest["verification"]}, indent=2))


if __name__ == "__main__":
    main()
