"""Reconstruct pre-chorus 2 camera zoom as log-space source contributions."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parents[2]/'docs/research/lateralus';raw=(D/'pre2-post2-camera.json').read_bytes();s=json.loads(raw);sr=(D/'choreography-snapshot.json').read_bytes();score=json.loads(sr);sha=lambda x:hashlib.sha256(x).hexdigest()
if sha(sr)!=s['reference_sha256'] or s['fps']!=60:raise ValueError('score/source identity')
p=s['prechorus2'];first,last=p['first_frame'],p['end_frame_exclusive'];g=p['guitar_multiplier'];k=p['kick_multiplier'];base=p['authored_zoom'];
if len(g)!=last-first or len(k)!=last-first or base<=0 or any(x<=0 for x in g+k):raise ValueError('invalid multiplier source')
base_log=math.log(base);glog=[math.log(x) for x in g];klog=[math.log(x) for x in k];err=0.
for j in range(len(g)):
 reconstructed=math.exp(base_log+glog[j]+klog[j]);err=max(err,abs(reconstructed-score['frames'][first+j][4]))
if err>2e-12:raise ValueError(f'zoom parity {err}')
out={'version':1,'reference_sha256':s['reference_sha256'],'source_sha256':sha(raw),'studio_feature_sha256':s['bands_sha256'],'fps':60,'first_frame':first,'end_frame_exclusive':last,'coordinate_space':'natural_log_zoom','composition':'add_log_then_exp','authored_log_zoom':base_log,'guitar_log_multiplier':glog,'kick_log_multiplier':klog,'source_gain_guitar':.21,'verification':{'frames':len(g),'max_zoom_error':err},'limitations':['The extracted traces are recorded studio source, not live guitar/kick analysis.','Log contributions sum because the original physical zoom is a product; the guitar and kick terms are not independent linear zoom offsets.','For edits use canonical Rust source replay; source-time gain, transition weights and downstream rotation gates are separate dependencies.','Offline deep zoom is a separate asset.']}
(D/'pre2-zoom-stack-evidence.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf-8');print(first,last,len(g),err)
