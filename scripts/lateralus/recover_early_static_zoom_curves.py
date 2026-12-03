"""Verify two cross-scene, original static-camera zoom holds."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'docs/research/lateralus';raw=(D/'opening-camera-components.json').read_bytes();src=json.loads(raw);score_raw=(D/'choreography-snapshot.json').read_bytes();score=np.asarray(json.loads(score_raw)['frames'])
if hashlib.sha256(score_raw).hexdigest()!=src['reference_sha256']:raise ValueError('score mismatch')
spans=[('verse1_prechorus',5931,9045),('postchorus1_verse2',10198,12212)];curves=[]
for name,first,last in spans:
 i=np.arange(first,last+1);t=i/60;start,end=t[0],t[-1];zoom=1.35;error=float(np.max(abs(score[i,4]-zoom)));rot=float(np.max(abs(score[i,9])))
 if max(error,rot)>1e-12:raise ValueError(f'{name} hold mismatch {error} {rot}')
 mid=(start+end)/2;node=1.6;curve=BPoly.from_derivatives([start,mid,end],[[0.,0.,0.],[np.log(node/zoom),0.,0.],[0.,0.,0.]])
 curves.append({'id':name,'reference_sha256':src['reference_sha256'],'fps':60,'first_frame':first,'end_frame_inclusive':last,'start_seconds':start,'end_seconds':end,'reference_zoom':zoom,'minimum_zoom':.01,'probe_time':mid,'probe_value':node,'probe_zoom':(zoom*np.exp(curve(t))).tolist(),'validation':{'approved_zoom_max_error':error,'max_rotation':rot}})
result={'version':1,'reference_sha256':src['reference_sha256'],'source_sha256':hashlib.sha256(raw).hexdigest(),'curves':curves,'scope':'Recorded static-camera studio holds; fixed handoffs. Interior nodes are new authoring controls.'}
(D/'early-static-zoom-curves.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print([(c['id'],len(c['probe_zoom']))for c in curves])
