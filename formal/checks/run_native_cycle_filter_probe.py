"""Run offline instrumentation against the actual private CycleBank primitive.

Reads a JSON request on stdin and writes JSON results on stdout. See the Rust
request structs in native_cycle_filter_probe.rs. No production source is edited.
run_probe_json(request_json) caches the temporary release build in this process.
Cargo uses --offline --locked with native-cycle-filter-probe.Cargo.lock:
install/cache the pinned dependencies before running.
"""
from __future__ import annotations

import atexit
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def _tool(name: str) -> str:
    located = shutil.which(name)
    if located is not None:
        return located
    candidate = Path.home() / ".cargo" / "bin" / name
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError(f"{name} is required for the native primitive probe")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extracted_functions(source: str) -> tuple[str, str, str]:
    """Fail closed if the source markers change; never silently use a mirror."""
    start_marker = "fn step_grid(grid: &mut [ScaleState], x: f64, dt_seconds: f64, cfg: &CycleBankConfig) {"
    calibration_marker = "        if dt_seconds != scale.calibration_dt_seconds {"
    loop_start = "        for stage in &mut scale.lowpass {"
    loop_end = "        scale.has_previous_output = true;"
    if any(source.count(marker) != 1 for marker in (start_marker, calibration_marker, loop_start, loop_end)):
        raise RuntimeError("Canonical source markers changed; review the probe extraction")
    prefix = source[source.index(start_marker):source.index(calibration_marker)]
    if not prefix.endswith("\n\n"):
        raise RuntimeError("Unexpected canonical filter/calibration boundary")
    prefix_function = prefix.replace("fn step_grid(", "fn native_filter_prefix(", 1) + "    }\n}\n"
    loop = source[source.index(loop_start):source.index(loop_end)]
    # Only identifiers change; coefficient arithmetic and update order are exact.
    cached_loop = loop.replace("scale.lowpass", "state").replace("scale.rho", "rho")
    cached_function = (
        "fn native_cached_lowpass(state: &mut [Complex64; ANALYTIC_STAGES], rho: f64, input: Complex64) -> Complex64 {\n"
        "    let mut stage_input = input;\n"
        + cached_loop.replace("&mut state", "&mut *state")
        + "    stage_input\n}\n"
    )
    return prefix_function + "\n" + cached_function, _sha256(prefix), _sha256(loop)


@lru_cache(maxsize=1)
def _build() -> Path:
    checks = Path(__file__).resolve().parent
    root = checks.parents[1]
    source_path = root / "runtime-core" / "src" / "cycle_bank.rs"
    source_bytes = source_path.read_bytes()
    lock_bytes = (checks / "native-cycle-filter-probe.Cargo.lock").read_bytes()
    source = source_bytes.decode("utf-8")
    extracted, prefix_sha, lowpass_sha = _extracted_functions(source)
    build_dir = Path(tempfile.mkdtemp(prefix="fractalsync-native-cycle-probe-"))
    atexit.register(shutil.rmtree, build_dir, ignore_errors=True)
    (build_dir / "src").mkdir()
    (build_dir / "Cargo.lock").write_bytes(lock_bytes)
    canonical = build_dir / "src" / "canonical.rs"
    canonical.write_bytes(
        source_bytes
        + b"\n\n"
        + extracted.encode("utf-8")
        + b"\n\n"
        + (checks / "native_cycle_filter_probe.rs").read_bytes()
    )
    (build_dir / "src" / "main.rs").write_text(
        "#![allow(dead_code)]\nmod canonical;\n"
        "fn main() -> Result<(), Box<dyn std::error::Error>> { canonical::research_probe_main() }\n",
        encoding="utf-8",
    )
    (build_dir / "Cargo.toml").write_text(
        '[package]\nname="native_cycle_filter_probe"\nversion="0.0.0"\nedition="2021"\n'
        '[dependencies]\nnum-complex="=0.4.6"\n'
        'serde={version="=1.0.228",features=["derive"]}\n'
        'serde_json={version="=1.0.149",features=["float_roundtrip"]}\n'
        '[profile.release]\nopt-level=3\n',
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PATH"] = str(Path(_tool("cargo")).parent) + os.pathsep + environment.get("PATH", "")
    environment["PROBE_CANONICAL_SHA256"] = hashlib.sha256(source_bytes).hexdigest()
    environment["PROBE_CARGO_LOCK_SHA256"] = hashlib.sha256(lock_bytes).hexdigest()
    environment["PROBE_PREFIX_SHA256"] = prefix_sha
    environment["PROBE_LOWPASS_SHA256"] = lowpass_sha
    environment["PROBE_RUSTC_VERSION"] = subprocess.check_output([_tool("rustc"), "--version"], text=True).strip()
    # Benchmarks state the compiler flags explicitly, so inherited overrides
    # would make the provenance claim false. This affects only this child build.
    for variable in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_TARGET_DIR"):
        environment.pop(variable, None)
    subprocess.run(
        [_tool("cargo"), "build", "--offline", "--locked", "--release", "--manifest-path", str(build_dir / "Cargo.toml")],
        check=True,
        env=environment,
        stdout=sys.stderr,
        stderr=sys.stderr,
    )
    suffix = ".exe" if os.name == "nt" else ""
    return build_dir / "target" / "release" / ("native_cycle_filter_probe" + suffix)


def run_probe_json(request_json: str) -> str:
    """Run actual native source; JSON input/output avoids ambiguous array types."""
    completed = subprocess.run(
        [str(_build())], input=request_json, text=True, capture_output=True, check=True
    )
    return completed.stdout


def main() -> None:
    print(run_probe_json(sys.stdin.read()), end="")


if __name__ == "__main__":
    main()
