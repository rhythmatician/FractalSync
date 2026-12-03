"""Sampled accessibility graph; each connected component uses one fixed camera pose.
Intermediate states are checked, not certified; no camera transit or continuous-time claim.
"""
from pathlib import Path
import itertools,json,time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from atlas import GL,FORMULA,SCENE,BASE,SLICES,change,cameras
from maps import instrument,VOLUME,visual,HALF
from bottleneck import widest
HERE=Path(__file__).resolve().parent
THRESHOLDS=(.04,.08,.12); COVERAGES=(.8,.95)

def check_pose(g,cov):
    return np.array([r['valid'] and r['hit']>=cov and r['unresolved']+r['invalid']<=.02 for r in g['poses']])

def main():
    gl=GL();programs={};summary={}
    for id,name,title,xk,xn,xs,yk,yn,ys in SLICES:
        start=time.monotonic();old=json.loads((HERE/'evidence'/f'{name}.json').read_text());h=HALF[id];base=dict(BASE[id]);eyes,fs,ups=cameras(id,base)
        if id not in programs:
            head='#version 330 core\n#define KIND '+str('ABCD'.index(id))+'\n';programs[id]=(gl.compile(head+instrument(FORMULA)+VOLUME),gl.compile(head+FORMULA+SCENE))
        vol,ray=programs[id];vertices=[c for r in old['rows'] for c in r];edges=[]
        def evaluate(x,y):
            p=dict(base);change(p,xk,x);change(p,yk,y);p.update(center=eyes[0],halfwidth=h,n=24)
            d=gl.draw(vol,24*24,24,p).reshape(24,24,24,4)[:,:,:,0];assert np.isfinite(d).all()
            b=widest(np.ascontiguousarray(d))[::-1]/h
            p.update(eyes=eyes,forwards=fs,ups=ups,resolution=[24.,16.],mode=2,steps=300);centers=gl.draw(ray,16,1,p)[0,:,0];p['mode']=1;g=visual(gl.draw(ray,384,16,p),centers)
            return b,g
        for j,i in itertools.product(range(len(ys)),range(len(xs))):
            for jj,ii in ((j+1,i),(j,i+1)):
                if jj>=len(ys) or ii>=len(xs):continue
                a,b=old['rows'][j][i],old['rows'][jj][ii];samples=[]
                for t in (.25,.5,.75):samples.append(evaluate((1-t)*xs[i]+t*xs[ii],(1-t)*ys[j]+t*ys[jj]))
                bottlenecks=[np.minimum(a['bottleneck_lo'],a['bottleneck_hi']),np.minimum(b['bottleneck_lo'],b['bottleneck_hi'])]+[s[0] for s in samples]
                gs=[a['geometry'],b['geometry']]+[s[1] for s in samples];minimum=np.min(bottlenecks,axis=0)
                edge=dict(a=j*len(xs)+i,b=jj*len(xs)+ii,minimum_axis_bottleneck=minimum.tolist(),min_pose_hit=np.min([[r['hit'] if r['valid'] and r['unresolved']+r['invalid']<=.02 else -1 for r in g['poses']] for g in gs],axis=0).tolist());edges.append(edge)
        counts={}
        for tau,cov in itertools.product(THRESHOLDS,COVERAGES):
            largest=0;best_pose=None;best_vertices=[];edge_count=0;allnodes=set()
            for pose in range(16):
                good=[i for i,v in enumerate(vertices) if max(np.minimum(v['bottleneck_lo'],v['bottleneck_hi']))>tau and check_pose(v['geometry'],cov)[pose]];allnodes.update(good)
                if not good:continue
                # An edge requires ONE common spanning axis across all sampled states.
                es=[(e['a'],e['b']) for e in edges if max(e['minimum_axis_bottleneck'])>tau and e['min_pose_hit'][pose]>=cov];edge_count+=len(es)
                a=np.zeros((len(vertices),len(vertices)),bool)
                for i,j in es:a[i,j]=a[j,i]=True
                _,lab=connected_components(csr_matrix(a[np.ix_(good,good)]),directed=False);sizes=np.bincount(lab);best=int(np.argmax(sizes));s=int(sizes[best])
                if s>largest:largest=s;best_pose=pose;best_vertices=[good[i] for i in range(len(good)) if lab[i]==best]
            counts[f'{tau:.2f}/{cov:.2f}']=dict(largest=largest,pose=best_pose,vertices=best_vertices,any_pose_vertices=len(allnodes),pose_edges=edge_count)
        (HERE/'evidence'/f'{name}_access.json').write_text(json.dumps(dict(name=name,edges=edges,counts=counts),allow_nan=False)+'\n');summary[name]=counts
        print(name,'access',counts['0.08/0.80']['largest'],counts['0.08/0.95']['largest'],'seconds',round(time.monotonic()-start,1),flush=True)
    (HERE/'evidence'/'access_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
