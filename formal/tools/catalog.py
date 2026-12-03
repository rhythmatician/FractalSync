"""Build a browsable project catalog from declarations extracted by Lean."""

from __future__ import annotations

import argparse
import json
import os
from collections import deque
from pathlib import Path
from typing import TypeAlias, Union
from urllib.parse import quote

JsonValue: TypeAlias = Union[
    None, bool, int, float, str, list["JsonValue"], dict[str, "JsonValue"]
]


def build_catalog(payload: JsonValue) -> dict[str, JsonValue]:
    """Add project-local reverse references and declaration-kind counts."""
    if not isinstance(payload, dict):
        raise ValueError("Lean export must be an object")
    raw_declarations = payload.get("declarations")
    raw_graph = payload.get("axiom_graph")
    if not isinstance(raw_declarations, list) or not isinstance(raw_graph, list):
        raise ValueError("Lean export needs declarations and an axiom graph")
    if not raw_declarations:
        raise ValueError("Lean catalog contains no declarations")

    declarations: dict[str, dict[str, JsonValue]] = {}
    for item in raw_declarations:
        if not isinstance(item, dict):
            raise ValueError("each declaration must be an object")
        name, kind, dependencies = item.get("name"), item.get("kind"), item.get("dependencies")
        if not isinstance(name, str) or not name:
            raise ValueError("each declaration needs a nonempty name")
        if not isinstance(kind, str) or not kind:
            raise ValueError(f"{name} needs a declaration kind")
        if not isinstance(dependencies, list) or not all(
            isinstance(dependency, str) for dependency in dependencies
        ):
            raise ValueError(f"{name} needs a list of dependency names")
        if name in declarations:
            raise ValueError(f"duplicate declaration: {name}")
        declarations[name] = item.copy()

    kernel_edges: dict[str, list[str]] = {}
    axiom_names: list[str] = []
    for node in raw_graph:
        if not isinstance(node, dict):
            raise ValueError("each axiom graph node must be an object")
        name, dependencies, is_axiom = node.get("name"), node.get("dependencies"), node.get("axiom")
        if not isinstance(name, str) or not name or not isinstance(is_axiom, bool):
            raise ValueError("invalid axiom graph node")
        if not isinstance(dependencies, list) or not all(isinstance(dep, str) for dep in dependencies):
            raise ValueError(f"{name} needs a list of kernel dependencies")
        if name in kernel_edges:
            raise ValueError(f"duplicate axiom graph node: {name}")
        kernel_edges[name] = [dep for dep in dependencies if isinstance(dep, str)]
        if is_axiom:
            axiom_names.append(name)

    missing = declarations.keys() - kernel_edges.keys()
    if missing:
        raise ValueError(f"axiom graph is missing project declarations: {', '.join(sorted(missing)[:5])}")

    kernel_reverse: dict[str, set[str]] = {name: set() for name in kernel_edges}
    for name, dependencies in kernel_edges.items():
        for dependency in dependencies:
            if dependency in kernel_reverse:
                kernel_reverse[dependency].add(name)
    axioms_by_declaration: dict[str, set[str]] = {name: set() for name in declarations}
    for axiom in sorted(axiom_names):
        pending = deque([axiom])
        visited = {axiom}
        while pending:
            name = pending.popleft()
            if name in axioms_by_declaration:
                axioms_by_declaration[name].add(axiom)
            for dependent in kernel_reverse[name]:
                if dependent not in visited:
                    visited.add(dependent)
                    pending.append(dependent)

    checks = payload.get("axiom_checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("Lean export needs axiom cross-checks")
    for check in checks:
        if not isinstance(check, dict):
            raise ValueError("invalid axiom cross-check")
        name, expected = check.get("name"), check.get("axioms")
        if not isinstance(name, str) or not isinstance(expected, list) or not all(
            isinstance(axiom, str) for axiom in expected
        ):
            raise ValueError("invalid axiom cross-check")
        expected_names = {axiom for axiom in expected if isinstance(axiom, str)}
        if name not in axioms_by_declaration or axioms_by_declaration[name] != expected_names:
            raise ValueError(f"axiom cross-check failed for {name}")

    expected_union = payload.get("axiom_union")
    if not isinstance(expected_union, list) or not all(isinstance(axiom, str) for axiom in expected_union):
        raise ValueError("Lean export needs an axiom union")
    actual_union: set[str] = set()
    for root_axioms in axioms_by_declaration.values():
        actual_union.update(root_axioms)
    if actual_union != {axiom for axiom in expected_union if isinstance(axiom, str)}:
        raise ValueError("axiom union does not match Lean's collector")

    reverse: dict[str, set[str]] = {name: set() for name in declarations}
    module_dependencies: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for name, item in declarations.items():
        kind = item["kind"]
        dependencies = item["dependencies"]
        module = item.get("module")
        if not isinstance(kind, str) or not isinstance(dependencies, list):
            raise ValueError(f"invalid declaration: {name}")
        if isinstance(module, str):
            module_dependencies.setdefault(module, set())
        counts[kind] = counts.get(kind, 0) + 1
        for dependency in dependencies:
            if isinstance(dependency, str) and dependency in reverse:
                reverse[dependency].add(name)
                dependency_module = declarations[dependency].get("module")
                if isinstance(module, str) and isinstance(dependency_module, str) and module != dependency_module:
                    module_dependencies[module].add(dependency_module)

    module_reverse: dict[str, set[str]] = {name: set() for name in module_dependencies}
    for module, dependencies in module_dependencies.items():
        for dependency in dependencies:
            module_reverse[dependency].add(module)

    result: list[JsonValue] = []
    for name in sorted(declarations):
        entry = declarations[name]
        reverse_names: list[JsonValue] = [item for item in sorted(reverse[name])]
        entry["reverse_dependencies"] = reverse_names
        declaration_axioms: list[JsonValue] = [item for item in sorted(axioms_by_declaration[name])]
        entry["axioms"] = declaration_axioms
        result.append(entry)
    modules: list[JsonValue] = []
    for module in sorted(module_dependencies):
        dependencies_json: list[JsonValue] = [name for name in sorted(module_dependencies[module])]
        reverse_json: list[JsonValue] = [name for name in sorted(module_reverse[module])]
        modules.append({"name": module, "dependencies": dependencies_json, "reverse_dependencies": reverse_json})
    return {"counts": dict(sorted(counts.items())), "declarations": result, "modules": modules}


def render_inventory(catalog: dict[str, JsonValue], output: Path) -> str:
    """Render a compact, module-grouped inventory from the validated catalog."""
    counts, declarations = catalog.get("counts"), catalog.get("declarations")
    if not isinstance(counts, dict) or not isinstance(declarations, list):
        raise ValueError("invalid catalog")
    lines = [
        "# Generated Lean declaration inventory", "",
        "Counts include generated helpers and attributed upstream backports.", "",
    ]
    for kind, count in sorted(counts.items()):
        lines.append(f"- {kind}: {count}")
    groups: dict[str, list[str]] = {}
    for entry in declarations:
        if not isinstance(entry, dict):
            raise ValueError("invalid catalog declaration")
        name, kind = entry.get("name"), entry.get("kind")
        module, source, line = entry.get("module"), entry.get("source"), entry.get("line")
        if not isinstance(name, str) or not isinstance(kind, str):
            raise ValueError("invalid catalog declaration")
        group = module if isinstance(module, str) else "Module unavailable"
        label = f"`{name}`"
        if isinstance(source, str):
            suffix = f"#L{line}" if isinstance(line, int) and not isinstance(line, bool) else ""
            try:
                relative = os.path.relpath(Path(__file__).resolve().parent.parent / source, output.resolve().parent)
            except ValueError:
                relative = ""
            if relative:
                label = f"[{label}]({quote(relative.replace(os.sep, '/'), safe='/')}{suffix})"
        groups.setdefault(group, []).append(f"- {label} — {kind}")
    for module, rows in sorted(groups.items()):
        lines.extend(["", f"## {module}", "", *rows])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON environment export produced by Lean")
    parser.add_argument("output", type=Path, help="path for the generated catalog")
    parser.add_argument("--inventory", type=Path, help="optional generated Markdown inventory")
    args = parser.parse_args()
    payload: JsonValue = json.loads(args.input.read_text(encoding="utf-8"))
    catalog = build_catalog(payload)
    args.output.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.inventory is not None:
        args.inventory.write_text(render_inventory(catalog, args.inventory), encoding="utf-8")


if __name__ == "__main__":
    main()
