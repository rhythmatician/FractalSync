#!/usr/bin/env python3
"""Post-hoc rate-pair invariance regressions; no inference is imported."""
from __future__ import annotations

import copy
import itertools
import unittest

from rescore_mixed_rhythm_rates import canonical_rate_error, corrected_truth_scores, physical_pairs, verify_permutations


class RateRescoreTests(unittest.TestCase):
    def test_exact_tie_counterexample(self) -> None:
        for estimated in ([2.0, 4.0], [4.0, 2.0]):
            score = canonical_rate_error(list(estimated), [1.0, 2.0])
            self.assertEqual(score["maximum_relative_error"], 1.0)
            self.assertEqual(physical_pairs(score), [(1.0, 2.0), (2.0, 4.0)])

    def test_both_truth_and_estimate_permutations(self) -> None:
        cases = [([2.0, 4.0], [1.0, 2.0]), ([1.0, 2.0], [2.0, 4.0]),
                 ([3.2, 4.8], [2.4, 3.2]), ([2.4, 3.232], [2.4, 3.232]),
                 ([1.1, 1.2], [1.0, 1.0]), ([1.2, 1.2], [1.0, 1.5])]
        for estimated, truth in cases:
            self.assertTrue(verify_permutations(estimated, truth))
            expected = canonical_rate_error(estimated, truth)
            for ep, tp in itertools.product(((0, 1), (1, 0)), repeat=2):
                score = canonical_rate_error([estimated[i] for i in ep], [truth[i] for i in tp])
                self.assertEqual(score["maximum_relative_error"], expected["maximum_relative_error"])
                self.assertEqual(physical_pairs(score), physical_pairs(expected))

    def test_correction_reports_changes_without_mutating_original(self) -> None:
        old = {"estimated_rates_hz": [4.0, 2.0], "truth_rates_hz": [1.0, 2.0],
               "estimate_indices_in_truth_order": [0, 1], "absolute_relative_errors": [3.0, 0.0],
               "maximum_relative_error": 3.0, "both_within_2pct": False, "both_within_5pct": False}
        original = {"status": "diagnostic_only", "matching_rule": "old",
                    "records": [{"origin": 562, "time_seconds": 12.0,
                                 "families": {"two_phase": old}}], "summary": {}}
        before = copy.deepcopy(original)
        corrected, audit = corrected_truth_scores(original)
        self.assertEqual(original, before)
        self.assertEqual(audit["maximum_relative_error_changed_rows"], 1)
        self.assertEqual(audit["assignment_changed_rows"], 1)
        self.assertEqual(audit["within_2pct_pass_count_delta"], 0)
        self.assertEqual(audit["within_5pct_pass_count_delta"], 0)
        self.assertEqual(corrected["summary"]["two_phase"]["maximum_relative_error"]["mean"], 1.0)

    def test_missing_source_skip_and_invalid_rates(self) -> None:
        original = {"status": "skipped_fewer_than_two_observed_sources", "records": [], "summary": {}}
        corrected, audit = corrected_truth_scores(original)
        self.assertEqual(corrected["status"], original["status"])
        self.assertEqual(audit["pair_rate_rows"], 0)
        for estimated, truth in [([0., 1.], [1., 2.]), ([float("nan"), 1.], [1., 2.]), ([1.], [1., 2.])]:
            with self.assertRaises(ValueError):
                canonical_rate_error(estimated, truth)


if __name__ == "__main__":
    unittest.main(verbosity=2)
