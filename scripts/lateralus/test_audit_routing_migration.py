"""Focused fixture tests for the read-only routing migration evidence audit."""
import json
import tempfile
import unittest
from pathlib import Path

from audit_routing_migration import Entry, audit_entry, digest


class AuditFixtureTests(unittest.TestCase):
    def test_inclusive_coverage_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evidence = root / "docs" / "research" / "lateralus"
            evidence.mkdir(parents=True)
            sources = root / "runtime-core" / "src"
            sources.mkdir(parents=True)
            (sources / "sample.rs").write_text("// test", encoding="utf-8")
            obj = {"reference_sha256": "score", "bands_sha256": "bands", "fps": 60, "first_frame": 3, "end_frame_inclusive": 4, "drive": [0.1, 0.2]}
            raw = json.dumps(obj).encode()
            (evidence / "sample.json").write_bytes(raw)
            entry = Entry("sample", "sample.json", "sample.rs", digest(raw), "candidate", None, ("drive",), "test")
            result = audit_entry(entry, root, "score")
            self.assertTrue(result["eligible_for_review"])
            self.assertEqual(result["coverage"], [{"first_frame": 3, "end_frame_exclusive": 5}])
            self.assertEqual(result["parity_gate"], "not_run")
            obj["drive"] = [0.1]
            (evidence / "sample.json").write_text(json.dumps(obj), encoding="utf-8")
            bad = audit_entry(entry, root, "score")
            self.assertFalse(bad["eligible_for_review"])
            self.assertIn("source hash mismatch", bad["errors"])
            self.assertIn("drive: length mismatch", bad["errors"])

    def test_wrong_score_and_missing_source_are_not_eligible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = Entry("missing", "missing.json", "missing.rs", "0" * 64, "candidate", None, (), "test")
            self.assertFalse(audit_entry(entry, root, "score")["eligible_for_review"])


if __name__ == "__main__":
    unittest.main()
