"""Offline replay of the frozen forward clocks, using the actual Rust seed evaluator."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.special import betainc, comb

ROOT = Path(__file__).resolve().parent
BASE = '6d71d619a651976855a564d7e4b7e8fc6319d61f'
RENDER = '243c3a5043e09d7a72ac46c338d25828b4fc7f7c'
SHADER_SHA = '9fb910c13640cd782851e26ae429fa886b38444172740047c703a2def8550679'
ADAPTER_SHA = 'f13ebb8e2371c9343bbd20806005abcfe0f5cd0a4ab2e24d372d6b2df0fcbfb6'
TS = np.arange(300)/30
IDENTITY = np.linspace(0, 1, 9)
START, END = [-.42, .08], [-.42, .43]


def source_time(b):
    b = np.asarray(b, dtype=float)
    assert b.shape == (9,) and np.isfinite(b).all() and b[0] == 0 and b[-1] == 1
    d = 8*np.diff(b)
    assert d.min() >= .35-1e-9 and d.max() <= 2.5+1e-9
    if np.array_equal(b, IDENTITY):
        return TS.copy()
    u = np.clip((TS-1)/8, 0, 1)[:, None]
    k = np.arange(9)
    w = (comb(8,k)*u**k*(1-u)**(8-k))@b
    t = np.where((TS<=1)|(TS>=9), TS, 1+8*w)
    assert np.all(np.diff(t)>0)
    return t


def camera(view, times):
    if view == 'overview':
        return np.broadcast_to([0., 0., .9], (len(times),3))
    if view == 'detail':
        return np.broadcast_to([0., .65, 2.5], (len(times),3))
    s = betainc(4,4,np.clip((times-1)/8,0,1))
    return np.stack([np.zeros_like(s), .65*s, np.exp(np.log(.9)+s*np.log(2.5/.9))],axis=-1)


def manifest(clocks):
    queries = {'shore': {}, 'sensitivity': {}}
    controls = {}
    for view, entries in clocks.items():
        for key, (seed, cam) in entries.items():
            metric, variant = key.split('/')
            track = 'forward-'+view+'/'+variant
            st, ct = source_time(seed), source_time(cam)
            if variant == 'joint':
                np.testing.assert_array_equal(st,ct)
            if variant in ('static_seed','moving_seed','locked_fit'):
                np.testing.assert_array_equal(ct,TS)
            queries[metric][track] = st.tolist()
            controls[(view,key)] = camera(view,ct)
    assert sum(len(t) for v in queries.values() for t in v.values()) == 7800
    cand = {'id':'forward','from':START,'to':END,'zoom':.9,'camera_center':[0.,0.],'queries':queries}
    reverse = {**cand,'id':'reverse','from':END,'to':START,'queries':{m:{'reverse/original':TS.tolist()} for m in queries}}
    return [cand,reverse],controls


def native_frames(native, controls):
    for (view,key), cams in controls.items():
        metric, variant = key.split('/')
        points = np.array(native['forward/'+metric]['tracks']['forward-'+view+'/'+variant])
        assert points.shape==(300,2) and np.isfinite(points).all()
        assert np.all(points[:31]==START) and np.all(points[270:]==END)
        for i,(c,a,t) in enumerate(zip(points,cams,TS)):
            p={'julia.seed_real':float(c[0]),'julia.seed_imag':float(c[1]),
               'camera.center_real':float(a[0]),'camera.center_imag':float(a[1]),
               'camera.zoom':float(a[2]),'camera.rotation':0.,'color.palette_phase':.35-.02*float(t),
               'color.saturation':.85,'color.brightness':.65}
            yield (view,key),i,{'time_seconds':float(t),'parameters':p}


def score(deltas):
    u=(TS[30:271]-1)/8
    steps=np.asarray(deltas)[30:271].copy();steps[0]=0
    total=float(steps.sum())
    if total<=1e-12: raise ValueError('no rendered activity')
    cdf=steps.cumsum()/total
    return {'E_pp':float(100*np.trapezoid(abs(cdf-betainc(4,4,u)),u)),
            'total_rgb':total,'raw_adjacent_rgb':list(deltas),'cdf':cdf.tolist()}


def render(native, controls, renderer):
    result={}; prev={}; deltas={}; endpoints={}
    for (view,key),i,f in native_frames(native,controls):
        img=renderer.draw(f)
        if i==0: deltas[(view,key)]=[0.]
        else: deltas[(view,key)].append(float(np.abs(img.astype(np.int16)-prev[(view,key)].astype(np.int16)).mean()))
        prev[(view,key)]=img
        if i in (30,270):
            anchor=(view,i)
            if anchor in endpoints: np.testing.assert_array_equal(img,endpoints[anchor])
            else: endpoints[anchor]=img
        if i==299:
            result.setdefault('forward-'+view,{})[key]=score(deltas[(view,key)])
            del prev[(view,key)]
    return result


def git_text(repo, rev, path):
    return subprocess.check_output(['git','-C',str(repo),'show',f'{rev}:{path}']).decode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path,help='checkout containing both pinned commits')
    parser.add_argument('output',type=Path)
    parser.add_argument('--width',type=int,default=555);parser.add_argument('--height',type=int,default=490)
    parser.add_argument('--offline',action='store_true')
    a=parser.parse_args();repo=a.repo.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('output must be empty')
    clocks=json.loads((ROOT/'clocks.json').read_text());queries,controls=manifest(clocks)
    (out/'queries.json').write_text(json.dumps(queries))
    shader=git_text(repo,RENDER,'shared/shaders/julia.frag');adapter=git_text(repo,RENDER,'scripts/project/render.mjs')
    assert hashlib.sha256(shader.encode()).hexdigest()==SHADER_SHA
    assert hashlib.sha256(adapter.encode()).hexdigest()==ADAPTER_SHA
    with tempfile.TemporaryDirectory(prefix='joint-replay-') as tmp:
        clone=Path(tmp)/'repo';subprocess.run(['git','clone','--shared','--no-checkout',str(repo),str(clone)],check=True)
        subprocess.run(['git','-C',str(clone),'checkout','--detach',BASE],check=True)
        dest=clone/'runtime-core/examples/joint_timing_query.rs'
        if dest.exists():raise ValueError('unexpected existing example')
        shutil.copyfile(ROOT/'native_query.rs',dest)
        cmd=['cargo','run','--locked','-p','runtime_core','--release','--features','experimental-sensitivity-atlas','--example','joint_timing_query']
        if a.offline:cmd.append('--offline')
        subprocess.run(cmd+['--',str(out/'queries.json'),str(out/'native-queries.json')],cwd=clone,check=True)
        native=json.loads((out/'native-queries.json').read_text())
        renderer_path=Path(tmp)/'egl.py';renderer_path.write_text(git_text(repo,RENDER,'scripts/project/metric-audition-egl.py'))
        spec=importlib.util.spec_from_file_location('egl',renderer_path)
        assert spec is not None and spec.loader is not None
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        renderer=mod.Renderer(a.width,a.height,shader,adapter)
        try:results=render(native,controls,renderer)
        finally:renderer.close()
    (out/'results.json').write_text(json.dumps({'resolution':[a.width,a.height],'fps':30,'backend':renderer.backend,'conditions':results},indent=2))
    for view,tracks in results.items():
        for key,r in tracks.items():print(view,key,r['E_pp'],r['total_rgb'])


if __name__=='__main__':main()
