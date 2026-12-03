"""Capture source-clock c and filtered inputs for the original Post 2 route."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def main()->None:
    bands_path,generator_path,prior_path,output=map(Path,sys.argv[1:5])
    raw=[p.read_bytes() for p in (bands_path,generator_path,prior_path)]
    proof=json.loads((DIR/"choreography-postchorus2-full-c-components.json").read_bytes())
    expected=[proof["source_bands_sha256"],proof["historical_replay_sha256"]["default"],proof["historical_snapshot_sha256"]["before_cardioid_run"]]
    if [hashlib.sha256(v).hexdigest() for v in raw]!=expected:raise ValueError("Post 2 studio source identity mismatch")
    bands=np.loadtxt(bands_path);generator=np.asarray(json.loads(raw[1])["frames"],dtype=float);prior=np.asarray(json.loads(raw[2])["frames"],dtype=float)
    if bands.shape[0]!=33856 or generator.shape!=(33856,10) or prior.shape!=generator.shape:raise ValueError("frame clock mismatch")
    low=np.zeros(33856);high=np.zeros(33856)
    for i in range(1,33856):low[i]=low[i-1]+.16*(bands[i,0]-low[i-1]);high[i]=high[i-1]+.16*(bands[i,2]-high[i-1])
    first,end=16320,17460;i=np.arange(first,end);x=np.arange(-32,33);kernel=np.exp(-.5*(x/8.)**2);kernel/=kernel.sum()
    imag=prior[:,1];radius=1.012+.004*np.tanh((imag-gaussian_filter1d(imag,8))/.035)
    join=json.loads((DIR/"post2-join-source.json").read_bytes());arc=json.loads((DIR/"post2-cardioid-source.json").read_bytes())
    error=max(float(np.max(abs(radius[16680:16896]-np.asarray(join["radius"])))),float(np.max(abs(radius[16896:17339]-np.asarray(arc["radius"])))))
    if error>1e-14:raise ValueError(f"wobble mismatch {error}")
    result={"version":1,"fps":60,"reference_sha256":proof["reference_sha256"],"bands_sha256":expected[0],"generator_sha256":expected[1],"prior_sha256":expected[2],"first_frame":first,"end_frame_exclusive":end,
            "base_seed":generator[i,:2].tolist(),"prior_seed":prior[i,:2].tolist(),"low":low[i].tolist(),"high":high[i].tolist(),"gaussian_kernel":kernel.tolist(),"verification":{"radius_error":error},
            "scope":"Recorded studio filtered inputs and seed history. Symmetric 65-tap Gaussian is noncausal."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8");print(f"Post 2 reactive source: {len(i)} frames, radius error {error:.3g}")

if __name__=="__main__":main()
