"""Verify the recovered Bernstein spline independently of scipy."""
import hashlib
import json
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class SwingZoomSplineTest(unittest.TestCase):
    def test_approved_frames_and_boundary_derivatives(self) -> None:
        artifact = json.loads((ROOT / "docs/research/lateralus/swing-zoom-spline.json").read_text(encoding="utf-8"))
        reference_bytes = (ROOT / "docs/research/lateralus/choreography-snapshot.json").read_bytes()
        self.assertEqual(hashlib.sha256(reference_bytes).hexdigest(), artifact["reference_sha256"])
        score = json.loads(reference_bytes)
        start, end = artifact["start_seconds"], artifact["end_seconds"]
        coeffs = artifact["bernstein_coefficients_log_zoom"]
        duration = end-start
        start_expected = artifact["start_log_value_velocity_acceleration"]
        end_expected = artifact["end_log_value_velocity_acceleration"]
        actual_start = (coeffs[0], 5*(coeffs[1]-coeffs[0])/duration, 20*(coeffs[2]-2*coeffs[1]+coeffs[0])/duration**2)
        actual_end = (coeffs[5], 5*(coeffs[5]-coeffs[4])/duration, 20*(coeffs[5]-2*coeffs[4]+coeffs[3])/duration**2)
        for actual, expected in zip(actual_start+actual_end, start_expected+end_expected):
            self.assertAlmostEqual(actual, expected, places=12)
        for i in range(artifact["first_frame"], artifact["first_frame"]+artifact["frame_count"]):
            u = (i/score["fps"]-start)/duration
            row = coeffs[:]
            while len(row) > 1:
                row = [(1-u)*a+u*b for a, b in zip(row, row[1:])]
            self.assertAlmostEqual(math.exp(row[0]), score["frames"][i][4], places=12)


if __name__ == "__main__":
    unittest.main()
