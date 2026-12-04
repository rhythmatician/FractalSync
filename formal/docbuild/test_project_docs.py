"""Checks for selection and source links in the project documentation build."""

import unittest

from project_docs import JsonValue, project_modules, rewrite_external_links


class ProjectDocsTests(unittest.TestCase):
    def test_only_project_modules_are_selected_once(self) -> None:
        catalog: JsonValue = {"modules": [{"name": "Mathlib.Data.Nat.Basic"},
                               {"name": "FractalSync.ScaleMetric"},
                               {"name": "FractalSync.Analysis.Fatou"},
                               {"name": "FractalSync.ScaleMetric"}]}
        self.assertEqual(project_modules(catalog), [
            "FractalSync", "FractalSync.Analysis.Fatou", "FractalSync.ScaleMetric"
        ])

    def test_empty_project_selection_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            project_modules({"modules": [{"name": "Mathlib.Data.Nat.Basic"}]})

    def test_import_links_use_upstream_docs_without_changing_project_links(self) -> None:
        html = ('<a href="../.././Mathlib/Data/Nat/Basic.html#Nat.add">upstream</a>'
                '<a href="../.././FractalSync/ScaleMetric.html#result">project</a>')
        result = rewrite_external_links(html, "FractalSync.Analysis.Fatou")
        self.assertIn('href="https://leanprover-community.github.io/mathlib4_docs/Mathlib/Data/Nat/Basic.html#Nat.add"', result)
        self.assertIn('href="../.././FractalSync/ScaleMetric.html#result"', result)

    def test_umbrella_page_resolves_import_links_from_site_root(self) -> None:
        html = '<a href="./Mathlib/Data/Nat/Basic.html">upstream</a>'
        result = rewrite_external_links(html, "FractalSync")
        self.assertIn('href="https://leanprover-community.github.io/mathlib4_docs/Mathlib/Data/Nat/Basic.html"', result)


if __name__ == "__main__":
    unittest.main()
