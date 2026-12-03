"""Behavioral checks for the generated Lean catalog."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CatalogCommandTests(unittest.TestCase):
    def test_catalog_links_project_dependents_and_counts_declaration_kinds(self) -> None:
        declarations = [
            {"name": "FractalSync.base", "kind": "theorem", "dependencies": ["Nat.add"],
             "source": "FractalSync/ScaleMetric.lean", "line": 95},
            {
                "name": "FractalSync.consequence",
                "kind": "theorem",
                "dependencies": ["FractalSync.base", "Nat.add"],
            },
            {"name": "FractalSync.measure", "kind": "definition", "dependencies": []},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "lean.json"
            target = Path(tmp) / "catalog.json"
            inventory = Path(tmp) / "inventory.md"
            graph = [{"name": item["name"], "dependencies": [], "axiom": False} for item in declarations]
            checks = [{"name": declarations[0]["name"], "axioms": []}]
            source.write_text(json.dumps({"declarations": declarations, "axiom_graph": graph, "axiom_checks": checks, "axiom_union": []}), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog.py")), str(source), str(target),
                 "--inventory", str(inventory)],
                check=True,
                capture_output=True,
                text=True,
            )
            result = json.loads(target.read_text(encoding="utf-8"))
            inventory_text = inventory.read_text(encoding="utf-8")
            relative_source = os.path.relpath(Path(__file__).resolve().parent.parent / "FractalSync/ScaleMetric.lean", tmp)

        self.assertEqual(result["counts"], {"definition": 1, "theorem": 2})
        self.assertEqual(result["declarations"][0]["reverse_dependencies"], ["FractalSync.consequence"])
        self.assertEqual(result["declarations"][1]["reverse_dependencies"], [])
        self.assertEqual(result["declarations"][0]["dependencies"], ["Nat.add"])
        self.assertIn("FractalSync.base", inventory_text)
        self.assertIn("theorem: 2", inventory_text)
        self.assertIn(f"{relative_source.replace(os.sep, '/')}#L95", inventory_text)

    def test_duplicate_declaration_names_are_rejected(self) -> None:
        duplicate = {"name": "FractalSync.duplicate", "kind": "theorem", "dependencies": []}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "lean.json"
            target = Path(tmp) / "catalog.json"
            source.write_text(json.dumps({"declarations": [duplicate, duplicate], "axiom_graph": []}), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog.py")), str(source), str(target)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate declaration", result.stderr)
            self.assertFalse(target.exists())

    def test_catalog_groups_references_between_project_modules(self) -> None:
        declarations = [
            {"name": "FractalSync.a", "module": "FractalSync.A", "kind": "theorem", "dependencies": []},
            {"name": "FractalSync.b", "module": "FractalSync.B", "kind": "theorem",
             "dependencies": ["FractalSync.a", "Nat.add"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "lean.json", Path(tmp) / "catalog.json"
            graph = [{"name": item["name"], "dependencies": [], "axiom": False} for item in declarations]
            checks = [{"name": declarations[0]["name"], "axioms": []}]
            source.write_text(json.dumps({"declarations": declarations, "axiom_graph": graph, "axiom_checks": checks, "axiom_union": []}), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog.py")), str(source), str(target)],
                check=True, capture_output=True, text=True,
            )
            result = json.loads(target.read_text(encoding="utf-8"))
            modules = {entry["name"]: entry for entry in result["modules"]}
            self.assertEqual(modules["FractalSync.B"]["dependencies"], ["FractalSync.A"])
            self.assertEqual(modules["FractalSync.A"]["reverse_dependencies"], ["FractalSync.B"])
            query = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog_query.py")),
                 str(target), "module", "FractalSync.A"],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(json.loads(query.stdout)["reverse_dependencies"], ["FractalSync.B"])

    def test_empty_export_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "lean.json"
            target = Path(tmp) / "catalog.json"
            source.write_text('{"declarations": [], "axiom_graph": []}', encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog.py")), str(source), str(target)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(target.exists())

    def test_transitive_axioms_follow_kernel_edges_even_through_cycles(self) -> None:
        declarations = [
            {"name": "Project.first", "kind": "theorem", "dependencies": []},
            {"name": "Project.second", "kind": "theorem", "dependencies": []},
        ]
        graph = [
            {"name": "Project.first", "dependencies": ["Shared.a"], "axiom": False},
            {"name": "Project.second", "dependencies": ["Shared.b"], "axiom": False},
            {"name": "Shared.a", "dependencies": ["Shared.b", "Axiom.one"], "axiom": False},
            {"name": "Shared.b", "dependencies": ["Shared.a", "Axiom.two"], "axiom": False},
            {"name": "Axiom.one", "dependencies": [], "axiom": True},
            {"name": "Axiom.two", "dependencies": [], "axiom": True},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "lean.json", Path(tmp) / "catalog.json"
            checks = [{"name": "Project.first", "axioms": ["Axiom.one", "Axiom.two"]}]
            source.write_text(json.dumps({"declarations": declarations, "axiom_graph": graph, "axiom_checks": checks, "axiom_union": ["Axiom.one", "Axiom.two"]}), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog.py")), str(source), str(target)],
                check=True, capture_output=True, text=True,
            )
            result = json.loads(target.read_text(encoding="utf-8"))
            for entry in result["declarations"]:
                self.assertEqual(entry["axioms"], ["Axiom.one", "Axiom.two"])

    def test_axiom_cross_check_rejects_a_mismatched_kernel_result(self) -> None:
        export = {
            "declarations": [{"name": "Project.result", "kind": "theorem", "dependencies": []}],
            "axiom_graph": [{"name": "Project.result", "dependencies": [], "axiom": False}],
            "axiom_checks": [{"name": "Project.result", "axioms": ["Axiom.missing"]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "lean.json", Path(tmp) / "catalog.json"
            source.write_text(json.dumps(export), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog.py")), str(source), str(target)],
                check=False, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("axiom cross-check", result.stderr)
            self.assertFalse(target.exists())

    def test_axiom_cross_check_is_required(self) -> None:
        export = {
            "declarations": [{"name": "Project.result", "kind": "theorem", "dependencies": []}],
            "axiom_graph": [{"name": "Project.result", "dependencies": [], "axiom": False}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "lean.json", Path(tmp) / "catalog.json"
            source.write_text(json.dumps(export), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog.py")), str(source), str(target)],
                check=False, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(target.exists())

    def test_axiom_union_must_match_lean_audit(self) -> None:
        export = {
            "declarations": [{"name": "Project.result", "kind": "theorem", "dependencies": []}],
            "axiom_graph": [{"name": "Project.result", "dependencies": [], "axiom": False}],
            "axiom_checks": [{"name": "Project.result", "axioms": []}],
            "axiom_union": ["Axiom.missing"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "lean.json", Path(tmp) / "catalog.json"
            source.write_text(json.dumps(export), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("catalog.py")), str(source), str(target)],
                check=False, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(target.exists())

    def test_query_finds_names_and_reports_a_dependency_neighborhood(self) -> None:
        catalog = {
            "counts": {"theorem": 2},
            "declarations": [
                {"name": "FractalSync.base", "kind": "theorem", "dependencies": ["Nat.add"],
                 "reverse_dependencies": ["FractalSync.consequence"]},
                {"name": "FractalSync.consequence", "kind": "theorem",
                 "dependencies": ["FractalSync.base"], "reverse_dependencies": []},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(json.dumps(catalog), encoding="utf-8")
            command = [sys.executable, str(Path(__file__).with_name("catalog_query.py")), str(path)]
            search = subprocess.run(command + ["search", "BASE"], check=True, capture_output=True, text=True)
            found = json.loads(search.stdout)
            self.assertEqual([entry["name"] for entry in found], ["FractalSync.base"])

            query = subprocess.run(
                command + ["neighbors", "FractalSync.base"], check=True, capture_output=True, text=True
            )
            neighborhood = json.loads(query.stdout)
            self.assertEqual(neighborhood["declaration"]["name"], "FractalSync.base")
            self.assertEqual(neighborhood["dependencies"], ["Nat.add"])
            self.assertEqual(neighborhood["reverse_dependencies"], ["FractalSync.consequence"])


if __name__ == "__main__":
    unittest.main()
