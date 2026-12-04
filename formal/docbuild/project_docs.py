"""Generate doc-gen4 pages for project modules without rendering dependencies."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import TypeAlias, Union
from urllib.parse import urljoin

JsonValue: TypeAlias = Union[None, bool, int, float, str, list["JsonValue"], dict[str, "JsonValue"]]


def project_modules(catalog: JsonValue) -> list[str]:
    if not isinstance(catalog, dict) or not isinstance(catalog.get("modules"), list):
        raise ValueError("catalog must contain a module list")
    modules = catalog["modules"]
    if not isinstance(modules, list):
        raise ValueError("catalog must contain a module list")
    names: set[str] = set()
    for entry in modules:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError("invalid catalog module")
        name = entry["name"]
        if isinstance(name, str) and name.startswith("FractalSync."):
            names.add(name)
    if not names:
        raise ValueError("catalog contains no FractalSync modules")
    return ["FractalSync", *sorted(names)]


def rewrite_external_links(html: str, module: str) -> str:
    """Send known imported-library links to the public Mathlib documentation."""
    origin = "https://project-docs.invalid/"
    parts = module.split(".")[:-1]
    base = origin + ("/".join(parts) + "/" if parts else "")
    upstream = "https://leanprover-community.github.io/mathlib4_docs/"
    roots = {"Mathlib", "Lean", "Init", "Std", "Lake", "Aesop", "Batteries", "Qq",
             "Plausible", "ProofWidgets", "LeanSearchClient", "ImportGraph"}

    def replace(match: re.Match[str]) -> str:
        link = match.group(1)
        resolved = urljoin(base, link)
        if resolved.startswith(origin):
            relative = resolved.removeprefix(origin)
            if relative.split("/", 1)[0] in roots:
                return f'href="{upstream}{relative}"'
        return match.group(0)

    return re.sub(r'href="([^"]+)"', replace, html)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    catalog: JsonValue = json.loads(args.catalog.read_text(encoding="utf-8"))
    modules = project_modules(catalog)
    formal = Path(__file__).resolve().parent.parent
    files = {".".join(p.relative_to(formal).with_suffix("").parts)
             for p in (formal / "FractalSync").rglob("*.lean")}
    if files != set(modules[1:]) or not (formal / "FractalSync.lean").is_file():
        raise ValueError("catalog modules do not match project source files; regenerate the catalog")

    build = Path(tempfile.mkdtemp(prefix="project-docs-", dir=".lake")).resolve()
    generator = str(args.generator.resolve())
    print(f"Generating {len(modules)} project modules in {build}", flush=True)
    subprocess.run([generator, "FractalSync", str(build), args.revision], check=True)
    for module in modules:
        page = build / "doc" / Path(*module.split(".")).with_suffix(".html")
        if not page.is_file():
            raise RuntimeError(f"doc-gen4 did not create {page}")
        html = page.read_text(encoding="utf-8")
        page.write_text(rewrite_external_links(html, module), encoding="utf-8")
    print(f"Project documentation: {build / 'doc'}", flush=True)


if __name__ == "__main__":
    main()
