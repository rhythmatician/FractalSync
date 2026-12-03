"""Export the offline bass estimate for the choreography timeline.

The input trace is produced by the separate bass comparison experiment; this
script does not infer pitch or reanalyze audio. Do not treat its smoothing or
whole-performance calibration as a causal live signal.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import TypedDict


class InputTrace(TypedDict):
    fps: float
    song_start: float
    signal: list[float]
    quality: list[float]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Offline pitch-trace JSON")
    parser.add_argument("reference", type=Path, help="Unmodified score JSON")
    parser.add_argument("output", type=Path, help="Timeline signal JSON")
    args = parser.parse_args()
    trace: InputTrace = json.loads(args.trace.read_text(encoding="utf-8"))
    fps = float(trace["fps"])
    start = float(trace["song_start"])
    values = [float(value) for value in trace["signal"]]
    confidence = [float(value) for value in trace["quality"]]
    if not (fps > 0 and values and len(values) == len(confidence)):
        raise ValueError("Trace must have a positive frame rate and matching nonempty arrays")
    if not all(math.isfinite(x) for x in values + confidence):
        raise ValueError("Trace values must be finite")
    result = {
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "signals": [
            {
                "id": "bass_contour_provisional",
                "label": "Bass pitch contour · provisional",
                "source": "Offline pitch estimate from separated studio bass",
                "units": "semitones relative to 98 Hz",
                "sample_rate_hz": fps,
                "start_seconds": start,
                "values": values,
                "confidence": confidence,
                "confidence_description": "Raw normalized autocorrelation at each frame, before median and Gaussian smoothing. The smoothed value may include neighboring frames with different confidence.",
                "confidence_threshold": 0.64,
                "status": "estimated",
                "availability": {
                    "kind": "partial",
                    "end_seconds_exclusive": start + len(values) / fps,
                    "outside_span": "unavailable",
                },
                "notes": [
                    "This is an estimate from an isolated bass stem, not observed ground-truth pitch.",
                    "The offline median and Gaussian smoothing use future samples; it is not a causal live feature.",
                    "Low-confidence samples were released toward neutral before smoothing; neutral is not evidence of a measured note.",
                    "Octave ambiguity remains, including at approximately 452.67 seconds.",
                ],
            }
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
