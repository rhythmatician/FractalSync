"""Replay the three documented Human camera retimes against their saved input."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

def ease(x):
    u=np.clip(x,0,1)
    return u**4*(35+u*(-84+u*(70-20*u)))
def retime(old,hold_end,shift,blend_start,blend_span):
    a=old.copy(); t=np.arange(len(a))/60
    i=np.flatnonzero((t>=399)&(t<hold_end));a[i]=old[399*60]
    j=np.flatnonzero((t>=hold_end)&(t<405.3));x=(t[j]-shift)*60
    lo=np.floor(x).astype(int);f=x-lo; rep=old[lo]*(1-f)+old[lo+1]*f
    w=ease((t[j]-blend_start)/blend_span);a[j]=rep+(old[j]-rep)*w
    return a

def main():
    before=Path(sys.argv[1]).read_bytes(); approved=Path(sys.argv[2]).read_bytes()
    src=json.loads(before);score=json.loads(approved)
    original=np.asarray(src['frames'])[:,9]; observed=np.asarray(score['frames'])[:,9]
    cue=next(t for t,label in src['cues'] if label=='Human - drum fill')
    a=retime(original,401.,401.-cue,404.2,1.1)
    a=retime(a,400.95,-.05,404.,1.3)
    a=retime(a,400.95,0.,404.,1.3)
    sl=slice(399*60,round(405.3*60));error=float(np.max(np.abs(a[sl]-observed[sl])))
    print(json.dumps({'input_sha256':hashlib.sha256(before).hexdigest(),'cue':cue,'max_rotation_error':error,'samples':len(a[sl])}))
    if error>1e-11:raise ValueError('unaccounted historical Human rotation changes')
    if len(sys.argv)==5:
        folder=Path(sys.argv[3]);target=Path(sys.argv[4])
        d=np.loadtxt(folder/'audit-swing-desired-default.csv',delimiter=',');e=np.loadtxt(folder/'audit-swing-desired-edited.csv',delimiter=',');plus=np.loadtxt(folder/'audit-swing-desired-plus.csv',delimiter=',')
        if d.shape!=(1998,2) or np.max(abs(e[:,1]-d[:,1]))>1e-14 or np.max(abs(e[:,0]+plus[:,0]-2*d[:,0]))>1e-12:raise ValueError('desired/zoom counterfactual mismatch')
        baseline=np.asarray(json.loads((folder/'audit-swing-rotation-default.json').read_bytes())['frames'])[:,9]
        edited=np.asarray(json.loads((folder/'audit-swing-rotation-edited.json').read_bytes())['frames'])[:,9]
        other=np.asarray(json.loads((folder/'audit-swing-rotation-plus.json').read_bytes())['frames'])[:,9]
        def recurrence(desired,zoom):
            out=[];state=baseline[372*60-1];prev=0.;prevz=1.4466492255647614
            for v,z in zip(desired,zoom):
                if z>=2.5 and prevz>=2.5:
                    state+=np.clip(v-prev,-.032,.032)*float(clip_smooth((z-2.5)/.25))
                prev=v;prevz=z;out.append(state)
            return np.array(out)
        def clip_smooth(x):
            x=np.clip(x,0,1);return x*x*x*(10+x*(-15+6*x))
        end=round(405.3*60); sl=slice(372*60,end)
        slope=(plus[:,0]-e[:,0])/.2
        errors=[float(np.max(abs(recurrence(desired,d[:,1])-expected[sl]))) for desired,expected in ((d[:,0],baseline),(e[:,0],edited),(plus[:,0],other))]
        if max(errors)>1e-11:raise ValueError(f'generator recurrence mismatch {errors}')
        out={'version':1,'reference_sha256':hashlib.sha256(approved).hexdigest(),'generator_sha256':hashlib.sha256((folder/'audit-swing-rotation-default.json').read_bytes()).hexdigest(),'pre_human_sha256':hashlib.sha256(before).hexdigest(),'fps':60,'first_frame':372*60,'end_frame_exclusive':end,'desired':d[:,0].tolist(),'gate_zoom':d[:,1].tolist(),'target_sensitivity':slope.tolist(),'initial_rotation':float(baseline[372*60-1]),'initial_desired':0.,'initial_zoom':1.4466492255647614,'probe_generator_rotation':edited[sl].tolist(),'probe_target':-1.2,'retime_input_rotation':original[372*60:end].tolist(),'retime_fill_time':cue,'validation':{'approved_human_error':error,'generator_recurrence_errors':errors,'affine_desired_error':float(np.max(abs(e[:,0]+plus[:,0]-2*d[:,0])))},'limitations':'Captured studio pre-spline generator clock; only through 405.3 seconds. Later rotation carries changed state and requires separate downstream replay.'}
        target.write_text(json.dumps(out,separators=(',',':'))+'\n')
        print('captured',target,errors)

if __name__=='__main__':main()
