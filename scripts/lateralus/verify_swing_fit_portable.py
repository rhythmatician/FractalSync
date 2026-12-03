"""Verify Swing's original nine-sample endpoint fit from captured values."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    artifact_path,score_path=map(Path,sys.argv[1:3])
    d=json.loads(artifact_path.read_bytes())
    score_bytes=score_path.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest()!=d["reference_sha256"]:
        raise ValueError("wrong score")
    fit=d["endpoint_estimator"]
    samples=np.asarray(fit["pre_edit_log_zoom_samples"],dtype=float)
    first,last=fit["frame_offsets_inclusive"]
    offsets=np.arange(first,last+1,dtype=float)/d["fps"]
    if len(samples)!=len(offsets) or len(samples)!=fit["sample_count"]:
        raise ValueError("invalid endpoint sample count")
    coefficients=np.polynomial.polynomial.polyfit(offsets,samples,fit["polynomial_degree"])
    expected=np.asarray(fit["fitted_coefficients"],dtype=float)
    fit_error=float(np.max(abs(coefficients-expected)))
    derivatives=np.array([samples[-first],coefficients[1],2*coefficients[2]])
    derivative_error=float(np.max(abs(derivatives-np.asarray(d["end_log_value_velocity_acceleration"]))))
    if max(fit_error,derivative_error)>1e-12:
        raise ValueError("endpoint fit differs from captured spline")
    print(json.dumps({"samples":len(samples),"fit_error":fit_error,"derivative_error":derivative_error}))


if __name__=="__main__":main()
