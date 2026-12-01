"""Verify one original bridge-base zoom counterfactual and coupled Swing gate."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import BPoly
ROOT=Path(__file__).resolve().parents[2];p=Path(sys.argv[1]);out=Path(sys.argv[2]);delta=float(sys.argv[3]) if len(sys.argv)>3 else .1;D=ROOT/'docs/research/lateralus'
def read(name):raw=(p/name).read_bytes();return raw,np.asarray(json.loads(raw)['frames'])
raw,base=read('audit-mapping-generator.json');edit_raw,edit=read('audit-bridge-zoom-small.json' if delta==.01 else 'audit-bridge-zoom-plus.json');bridge=json.loads((D/'bridge-zoom-baseline.json').read_bytes());long=json.loads((D/'swing-long-rotation-inputs.json').read_bytes())
if hashlib.sha256(raw).hexdigest()!=bridge['generator_sha256']:raise ValueError('wrong generator')
first,end=bridge['first_frame'],bridge['end_frame_exclusive'];i=np.arange(first,end);timed=np.asarray(bridge['generator_timed_zoom']);previous=np.asarray(bridge['generator_transition_from']);mix=np.asarray(bridge['generator_transition_weight']).copy();u=np.clip((i/60-289.)/.05,0,1);mix[i<297*60]=u[i<297*60]**3*(10+u[i<297*60]*(-15+6*u[i<297*60]));old=previous*(timed/previous)**mix;newprev=previous+np.where(i>=297*60,delta,0);newtimed=timed+delta;new=newprev*(newtimed/newprev)**mix
zoom_error=float(np.max(abs((new-old)-(edit[i,4]-base[i,4]))))
gate=np.asarray(long['gate_zoom']);newgate=gate.copy();t=np.arange(len(gate))/60;u=np.clip(t/1.1,0,1);w=u*u*u*(10+u*(-15+6*u));newgate[:72]=gate[:72]*((gate[0]+delta)/gate[0])**(1-w[:72]);captured=np.loadtxt(p/('audit-bridge-zoom-small-gate.csv' if delta==.01 else 'audit-bridge-zoom-gate.csv'))[6:78];gate_error=float(np.max(abs(newgate[:72]-captured)))
def run(z,initial_z):
 state=long['initial_rotation'];prev=long['initial_desired'];prevz=initial_z;out=[]
 for v,zv,push in zip(long['desired'],z,long['vocal_push']):
  if push or (zv>=2.5 and prevz>=2.5):
   x=np.clip((zv-2.5)/.25,0,1);gain=1. if push else x*x*x*(10+x*(-15+6*x));state+=np.clip(v-prev,-.032,.032)*gain
  prev=v;prevz=zv;out.append(state)
 return np.array(out)
rotation_error=float(np.max(abs(run(newgate,long['initial_zoom']+delta)-edit[372*60:527*60+1,9])))
if max(zoom_error,gate_error,rotation_error)>1e-11:
 err=abs((new-old)-(edit[i,4]-base[i,4]));j=np.argmax(err);print('worst',i[j]/60, 'mix',mix[j], 'pred',(new-old)[j],'actual',edit[i[j],4]-base[i[j],4]);raise ValueError([zoom_error,gate_error,rotation_error])
spline=json.loads((D/'swing-zoom-spline.json').read_bytes());start=float(np.exp(spline['start_log_value_velocity_acceleration'][0]));t=np.arange(288)/60;u=np.clip(t/4.8,0,1);basis=1-u**3*(10+u*(-15+6*u));score=json.loads((D/'choreography-snapshot.json').read_bytes());z0=np.asarray(score['frames'])[22272:22560,4];predicted=z0*np.exp(np.log((start+delta)/start)*basis)
pre_raw=(p/'lateralus-before-spiral-zoom-smoothing.json').read_bytes()
if hashlib.sha256(pre_raw).hexdigest()!=spline['source_sha256']:raise ValueError('Swing pre-spline identity mismatch')
pre=np.asarray(json.loads(pre_raw)['frames'])[:,4];modified=pre+(edit[:,4]-base[:,4]);left=round(371.2*60);right=376*60;index=np.arange(right-4,right+5);q=np.log(modified);coeff=np.polynomial.polynomial.polyfit((index-right)/60,q[index],3);curve=BPoly.from_derivatives([371.2,376.],[[q[left],0.,0.],[q[right],coeff[1],2*coeff[2]]]);original_script=np.exp(curve(np.arange(left,right)/60));spline_error=float(np.max(abs(predicted-original_script)))
if spline_error>1e-11:raise ValueError(f'Swing source spline counterfactual mismatch {spline_error}')
result={'version':1,'reference_sha256':bridge['reference_sha256'],'generator_sha256':hashlib.sha256(raw).hexdigest(),'probe_sha256':hashlib.sha256(edit_raw).hexdigest(),'base_reference':1.35,'base_probe':1.35+delta,'first_frame':first,'bridge_generator_zoom_delta':(new-old).tolist(),'swing_spline_start_reference':start,'swing_spline_probe_zoom':predicted.tolist(),'swing_gate_probe_zoom':newgate[:72].tolist(),'rotation_probe_delta':(run(newgate,long['initial_zoom']+delta)-run(gate,long['initial_zoom'])).tolist(),'validation':{'bridge_generator_zoom':zoom_error,'swing_gate':gate_error,'generator_rotation':rotation_error,'original_scipy_spline':spline_error},'limitations':'One studio counterfactual. Swing spline counterfactual independently recomputed from the exact historical BPoly command; full choreography and live spiral geometry require their own replay. Live spiral geometry and offline clip remain separate.'}
out.write_text(json.dumps(result,separators=(',',':'))+'\n');print(result['validation'])
