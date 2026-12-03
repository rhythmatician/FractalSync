"""Independent NumPy counterfactual for joint held fade and low gain."""
from pathlib import Path
import hashlib,json
import numpy as np
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=(D/'held-brightness-fade-inputs.json').read_bytes();s=json.loads(raw);v=np.asarray(s['inputs']);shape=v[:,0];low=v[:,1];auto=(.55-.3)*shape*.48;drive=(.55-.3)*shape*.2*low;low_change=(.2-.31)*low*(1-.55*shape);out={'source_sha256':hashlib.sha256(raw).hexdigest(),'reference_sha256':s['reference_sha256'],'first_frame':s['first_frame'],'automation_delta':auto.tolist(),'drive_delta':drive.tolist(),'joint_delta':(auto+drive+low_change).tolist()};(D/'held-brightness-fade-probe.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(len(shape))
