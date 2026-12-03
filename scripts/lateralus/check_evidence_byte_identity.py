"""Check captured evidence bytes without rewriting or normalizing an input."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs/research/lateralus/evidence-byte-identities.json"


@dataclass(frozen=True)
class Identity:
    path: str
    sha256: str
    normalized_lf_sha256: str | None = None


def read_manifest() -> tuple[Identity, list[Identity]]:
    match json.loads(MANIFEST.read_text(encoding="utf-8")):
        case {
            "version": 1,
            "approved_score": {"path": str(score_path), "sha256": str(score_sha)},
            "restored": list(entries),
        }:
            score = Identity(score_path, score_sha)
        case _:
            raise ValueError("invalid evidence identity manifest")
    restored: list[Identity] = []
    for entry in entries:
        match entry:
            case {
                "path": str(path),
                "sha256": str(expected),
                "normalized_lf_sha256": str(normalized),
            }:
                restored.append(Identity(path, expected, normalized))
            case _:
                raise ValueError("invalid restored evidence identity")
    paths: set[str] = set()
    for identity in [score, *restored]:
        relative = PurePosixPath(identity.path)
        if relative.is_absolute() or ".." in relative.parts or identity.path in paths:
            raise ValueError(f"invalid or duplicate evidence path: {identity.path}")
        paths.add(identity.path)
        for digest in [identity.sha256, identity.normalized_lf_sha256]:
            if digest is not None and (
                len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError(f"invalid SHA-256 for {identity.path}")
    return score, restored


def main() -> int:
    try:
        score, restored = read_manifest()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    errors: list[str] = []
    for identity in [score, *restored]:
        try:
            raw = (ROOT / identity.path).read_bytes()
        except OSError as error:
            errors.append(f"{identity.path}: {error}")
            continue
        actual = hashlib.sha256(raw).hexdigest()
        if actual != identity.sha256:
            errors.append(f"{identity.path}: expected {identity.sha256}, got {actual}")
        # This second comparison audits the restoration itself. It never makes
        # an input acceptable when its exact-byte identity above has failed.
        if identity.normalized_lf_sha256 is not None:
            normalized = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
            if normalized != identity.normalized_lf_sha256:
                errors.append(f"{identity.path}: content changed beyond line endings")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        f"Evidence byte identities: {len(restored)} restored artifacts and the "
        "approved score match; LF-normalized payloads are unchanged."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
