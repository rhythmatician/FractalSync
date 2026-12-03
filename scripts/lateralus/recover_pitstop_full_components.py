"""Replay both historical pitstop paths and separate their source inputs.

Usage: python recover_pitstop_full_components.py SCORE BANDS3 BANDS5 BEFORE_ADVANCE BEFORE_REACTIVE REPLAY_DIR OUTPUT
Counterfactuals include seed-dependent nearest-route selection, source clock
advance and cardioid limiter. Gaussian filters are noncausal studio evidence.
"""
# Historical recovery oracle; Rust authority: runtime-core/src/model_io.rs (fixed_point_effect_headings), runtime-core/src/choreography_solo2_joint.rs.
# Executable parity and its limits: backend/tests/test_lateralus_recovery_parity.py.

from pathlib import Path
import hashlib,json,math,sys
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d


def scale_heading(route: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Historical NumPy oracle on the regular repelling fixed-point chart."""
    lam=1-np.sqrt(1-4*route)
    rate=-2/(lam*(1-lam))
    return np.conjugate(rate)/abs(rate)


def main() -> None:
    score_path,b3,b5,before_path,react_path,root,out=map(Path,sys.argv[1:])
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def load(p):return json.loads(p.read_text(encoding='utf-8'))
    score=load(score_path);frames=np.asarray(score['frames'],float);before=np.asarray(load(before_path)['frames'],float);historical=np.asarray(load(react_path)['frames'],float);bands=np.loadtxt(b3);bands5=np.loadtxt(b5);n=len(frames)
    if score['fps']!=60 or any(len(a)!=n for a in (before,historical,bands,bands5)) or np.max(abs(bands[:,:3]-bands5[:,:3]))>1e-12:raise ValueError('Clock or band mismatch')
    names=['default','base','cyan','magenta','radial'];paths={name:root/f'pitstop-full-recovery-{name}.json' for name in names};r={name:np.asarray(load(p)['frames'],float) for name,p in paths.items()};t=np.arange(n)/60
    source_error=float(np.max(abs(r['default'][432*60:441*60+2,:2]-before[432*60:441*60+2,:2])))
    if source_error>2e-12:raise ValueError(f'Original generator source mismatch {source_error}')
    smooth3=lambda x:(u:=np.clip(x,0,1))**3*(10-15*u+6*u*u)
    ease=lambda x:(u:=np.clip(x,0,1))**4*(35-84*u+70*u*u-20*u**3)
    def shore(theta,gap):
     z=np.exp(1j*theta);tangent=.5j*(z-z*z);return z/2-z*z/4+gap*(-1j*tangent/abs(tangent))
    def inside(z):
     x=z.real;y=z.imag;q=(x-.25)**2+y*y;return q*(q+x-.25)<=y*y/4
    low=gaussian_filter1d(bands[:,0],1.2);low-=gaussian_filter1d(low,18);high=gaussian_filter1d(bands[:,2],1.2);high-=gaussian_filter1d(high,18);zeros=np.zeros(n);grid=np.linspace(.2,math.pi-.001,30000);candidate=shore(grid,.018);idx=np.arange(432*60,439*60+1);tt=t[idx]
    def simulate(mode,low_signal,high_signal):
     data=r[mode];seed=data[:,0]+1j*data[:,1];shift=smooth3((t-437))*(1-smooth3(t-440));advance=(t>=437)&(t<=441);advanced=seed.copy();advanced[advance]=np.interp(t[advance]+shift[advance],t,seed.real)+1j*np.interp(t[advance]+shift[advance],t,seed.imag)
     original=advanced[idx];start=advanced[432*60];dest=advanced[439*60];theta0=grid[np.argmin(abs(candidate-start))];th1,th2=2.27,1.35;th3=grid[np.argmin(abs(candidate-dest))];theta=np.full(len(idx),theta0)
     for t0,t1,a,b_ in [(432,435.05,theta0,th1),(436.36,437.03,th1,th2),(438.34,439,th2,th3)]:theta+=(b_-a)*ease((tt-t0)/(t1-t0))
     route=shore(theta,.018);w=ease(tt-432);route=original+(route-original)*w;w=ease((tt-(439-.45))/.45);route=route+(dest-route)*w;naive=route.copy()
     # The second edit uses the previously saved naive route as input.
     old=naive;dest=naive[-1];theta0=grid[np.argmin(abs(candidate-old[0]))];th1,th2=3*math.pi/4,2*math.pi/5;th3=grid[np.argmin(abs(candidate-dest))];theta=theta0+(th1-theta0)*ease((tt-432)/(434.72-432))+(th2-th1)*ease((tt-436.03)/(436.70-436.03))+(th3-th2)*ease((tt-437.68)/(439-437.68));gap=.018+(.025-.018)*ease((tt-432)/(434.72-432))+(.055-.025)*ease((tt-436.03)/(436.70-436.03))+(.018-.055)*ease((tt-437.68)/(439-437.68));route=shore(theta,gap);w=ease(tt-432);route=old+(route-old)*w;w=ease((tt-(439-.45))/.45);route=route+(dest-route)*w
     scale=scale_heading(route);turn=1j*scale;gain=ease((tt-432)/.6)*(1-ease((tt-(439-.18))/.18));delta=(.030*low_signal[idx]*scale+.022*high_signal[idx]*turn)*gain;factor=np.ones(len(idx))
     for _ in range(18):factor[inside(route+factor*delta)]*=.5
     return naive,route+factor*delta
    naive,actual=simulate('default',low,high);original_expected=historical[idx,0]+1j*historical[idx,1];prior_error=float(np.max(abs(naive-original_expected)));expected=frames[idx[:-1],0]+1j*frames[idx[:-1],1];error=float(np.max(abs(actual[:-1]-expected)))
    if max(prior_error,error)>2e-12:raise ValueError(f'History mismatch naive={prior_error}, score={error}')
    base=simulate('base',zeros,zeros)[1][:-1];terms={'timed_baseline':base}
    for name in ['cyan','magenta','radial']:terms['prior_'+name]=simulate(name,zeros,zeros)[1][:-1]-base
    terms['low']=simulate('base',low,zeros)[1][:-1]-base;terms['high']=simulate('base',zeros,high)[1][:-1]-base;terms['interaction']=actual[:-1]-sum(terms.values())
    labels={'timed_baseline':('Timed route baseline','Zeroed-input prior generator, source-clock advance and both geometry paths.'),'prior_cyan':('Prior solo cyan','Prior solo low-band cyan through retiming, endpoint selection and both paths.'),'prior_magenta':('Prior solo magenta','Prior solo high-band magenta through retiming, endpoint selection and both paths.'),'prior_radial':('Prior solo radius','Prior solo low-band radius through retiming, endpoint selection and both paths.'),'low':('Pitstop cyan low RMS','Filtered low-band contribution through the actual cardioid limiter.'),'high':('Pitstop magenta high RMS','Filtered high-band contribution through the actual cardioid limiter.'),'interaction':('Nonlinear interaction','Combined result minus isolated counterfactuals; includes path selection and limiter coupling.')}
    signals=[]
    for name,value in terms.items():
     for axis,part in [('re',value.real),('im',value.imag)]:signals.append({'id':f'{name}_{axis}','label':labels[name][0],'source':labels[name][1],'units':'complex c','values':part.tolist()})
    result={'reference_sha256':sha(score_path),'bands_sha256':sha(b3),'source_bands_sha256':sha(b5),'historical_snapshot_sha256':{'before_advance':sha(before_path),'before_reactive':sha(react_path)},'historical_replay_sha256':{name:sha(path) for name,path in paths.items()},'sample_rate_hz':60,'start_seconds':432.,'end_seconds':439.,'max_reference_error':error,'max_naive_error':prior_error,'max_generator_source_error':source_error,'signals':signals,'provenance_note':'Counterfactuals include source-time advance, two path constructions and shared cardioid limiter; Gaussian filters use future samples.'};out.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8');print(f'{len(idx)-1} frames; naive error {prior_error:.3g}; approved score error {error:.3g}')


if __name__ == "__main__":
    main()
