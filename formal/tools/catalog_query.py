"""Search a generated declaration catalog or inspect one direct neighborhood."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from catalog import JsonValue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("mode", choices=("search", "neighbors", "module"))
    parser.add_argument("query", help="substring to search, or exact declaration or module name")
    args = parser.parse_args()
    payload: JsonValue = json.loads(args.catalog.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        parser.error("catalog must be an object")
    declarations = payload.get("modules" if args.mode == "module" else "declarations")
    if not isinstance(declarations, list):
        parser.error("catalog lacks the requested entries")
    entries: list[dict[str, JsonValue]] = []
    for entry in declarations:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            parser.error("catalog has an invalid declaration")
        entries.append(entry)

    if args.mode == "search":
        needle: str = args.query.casefold()
        result: JsonValue = [
            entry for entry in entries
            if any(
                isinstance(value, str) and needle in value.casefold()
                for value in (entry.get("name"), entry.get("statement"), entry.get("docstring"))
            )
        ]
    elif args.mode == "neighbors":
        matches = [entry for entry in entries if entry["name"] == args.query]
        if len(matches) != 1:
            parser.error("neighbors requires one exact declaration name")
        entry = matches[0]
        result = {
            "declaration": entry,
            "dependencies": entry.get("dependencies"),
            "reverse_dependencies": entry.get("reverse_dependencies"),
        }
    else:
        matches = [entry for entry in entries if entry["name"] == args.query]
        if len(matches) != 1:
            parser.error("module requires one exact module name")
        result = matches[0]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
