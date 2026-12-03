"""Export and verify the historical, authored Swing log-zoom spline.

Arguments: score immediately before the smoothing edit, approved score,
output JSON. The end derivatives are estimated exactly as in the saved edit.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BPoly


def main() -> None:
    source_path, approved_path, output_path = map(Path, sys.argv[1:4])
    source_bytes, approved_bytes = source_path.read_bytes(), approved_path.read_bytes()
    source, approved = json.loads(source_bytes), json.loads(approved_bytes)
    fps = source["fps"]
    if fps != approved["fps"]:
        raise ValueError("score frame rates differ")
    source_frames = np.asarray(source["frames"], dtype=np.float64)
    approved_frames = np.asarray(approved["frames"], dtype=np.float64)
    if source_frames.shape != approved_frames.shape:
        raise ValueError("score frame counts differ")
    start, end = 371.2, 376.0
    lo, hi = round(start*fps), round(end*fps)
    q = np.log(source_frames[:, 4])
    neighborhood = np.arange(hi-4, hi+5)
    coef = np.polynomial.polynomial.polyfit((neighborhood-hi)/fps, q[neighborhood], 3)
    start_derivatives = [q[lo], 0., 0.]
    end_derivatives = [q[hi], coef[1], 2.*coef[2]]
    curve = BPoly.from_derivatives([start, end], [start_derivatives, end_derivatives])
    times = np.arange(len(source_frames))/fps
    frame_indices = np.flatnonzero((times >= start) & (times < end))
    log_prediction = curve(times[frame_indices])
    prediction = np.exp(log_prediction)
    expected = approved_frames[frame_indices, 4]
    if np.any(expected <= 0):
        raise ValueError("approved zoom must be positive")
    max_abs = float(np.max(np.abs(prediction-expected)))
    max_rel = float(np.max(np.abs(prediction-expected)/expected))
    max_log = float(np.max(np.abs(log_prediction-np.log(expected))))
    if max_abs > 1e-12:
        raise ValueError(f"spline does not reproduce approved zoom: {max_abs}")
    result = {
        "version": 1,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "reference_sha256": hashlib.sha256(approved_bytes).hexdigest(),
        "parameter": "camera_zoom", "space": "natural_log_zoom",
        "interpolation": "quintic_hermite", "start_seconds": start, "end_seconds": end,
        "interval": "half_open", "fps": fps, "first_frame": int(frame_indices[0]),
        "frame_count": len(frame_indices),
        "start_log_value_velocity_acceleration": [float(x) for x in start_derivatives],
        "end_log_value_velocity_acceleration": [float(x) for x in end_derivatives],
        "endpoint_estimator": {
            "source": "pre-edit log zoom", "center_seconds": end,
            "frame_offsets_inclusive": [-4, 4], "sample_count": 9,
            "pre_edit_log_zoom_samples": [float(x) for x in q[neighborhood]],
            "polynomial_degree": 3,
            "time_coordinate": "(frame_index - round(end_seconds * fps)) / fps, in seconds",
            "fit": "numpy.polynomial.polynomial.polyfit least squares; increasing-power coefficients",
            "velocity": "coefficient[1]", "acceleration": "2 * coefficient[2]",
            "fitted_coefficients": [float(x) for x in coef],
            "end_log_value": "pre-edit log zoom at the center frame, not fitted intercept"
        },
        "bernstein_coefficients_log_zoom": [float(x) for x in curve.c[:, 0]],
        "verification": {"max_absolute_zoom_error": max_abs, "max_relative_zoom_error": max_rel,
                         "max_absolute_log_zoom_error": max_log,
                         "boundary_log_derivatives": [[float(curve.derivative(n)(x)) for n in range(3)] for x in (start, end)]},
        "provenance": "Captured session command 39672; end derivatives fit to nine original log-zoom frames; read-only studio automation."
    }
    output_path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result["verification"]))


if __name__ == "__main__":
    main()
