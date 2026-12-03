"""Verify the studio pit-stop requests, bases, and cardioid correction."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def main() -> None:
    data = json.loads((DIR / "pitstop-components.json").read_bytes())
    raw = (DIR / "choreography-snapshot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    score = json.loads(raw)["frames"]
    first = data["first_frame"]
    # The final sample is the source endpoint; the next section owns it.
    samples = data["frames"][:-1]
    error = basis_error = request_error = correction_peak = 0.0
    for i, frame in enumerate(samples):
        cyan = complex(*frame["cyan_basis"])
        magenta = complex(*frame["magenta_basis"])
        basis_error = max(basis_error, abs(abs(cyan)-1.0), abs(magenta-1j*cyan))
        requested = []
        for name, basis in (("cyan", cyan), ("magenta", magenta)):
            value = complex(*frame[name+"_request"])
            request_error = max(request_error, abs(value-frame[name+"_scalar"]*basis))
            requested.append(value)
        correction = complex(*frame["constraint_correction"])
        correction_peak = max(correction_peak, abs(correction))
        result = complex(*frame["authored"])+sum(requested)+correction
        saved = complex(*frame["final"])
        actual = complex(*score[first+i][:2])
        error = max(error, abs(result-saved), abs(saved-actual))
    if max(error, basis_error, request_error) > 1e-12 or not math.isfinite(correction_peak):
        raise ValueError(f"pit-stop replay mismatch: {error}, {basis_error}, {request_error}")
    print(f"pit-stop requests: {len(samples)} frames, error {error:.3g}, basis error {basis_error:.3g}, correction peak {correction_peak:.3g}")


if __name__ == "__main__":
    main()
