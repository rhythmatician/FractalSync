"""Independent NumPy bridge-base and future-target edited-gain probe."""
from pathlib import Path
import hashlib,json
import numpy as np
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=(D/'bridge-brightness-base-source.json').read_bytes();s=json.loads(raw);target=json.loads((D/'bridge-swing-brightness-target.json').read_bytes());t=(s['first_frame']+np.arange(len(s['sensitivity'])))/60;g=np.interp(t,[289.,372.],[.35,.45]);base_delta=(g-.396)*np.asarray(s['sensitivity']);target_delta=(.063-.126)*np.asarray(target['bridge_sensitivity']);out={'source_sha256':hashlib.sha256(raw).hexdigest(),'reference_sha256':s['reference_sha256'],'first_frame':s['first_frame'],'base_delta':base_delta.tolist(),'target_delta':target_delta.tolist(),'joint_delta':(base_delta+target_delta).tolist()};(D/'bridge-brightness-base-probe.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(len(t))
