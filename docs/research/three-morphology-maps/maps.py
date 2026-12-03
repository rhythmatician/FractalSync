"""Offline research only, GPL-3.0-only. Instrument the finite atlas formulas."""
import json, time, itertools, argparse
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number
from bottleneck import widest
from atlas import GL,FORMULA,SCENE,BASE,SLICES,change,cameras
HERE=Path(__file__).resolve().parent
HALF={'A':.85,'B':.85,'C':.45,'D':.85}
FACE=ndi.generate_binary_structure(3,1); CORNER=ndi.generate_binary_structure(3,3)
DIAG='''
float logscale,prefix,count;bool escaped;
int foldcode(vec3 z,vec3 a){ivec3 f=ivec3(lessThan(z,-a))+2*ivec3(greaterThan(z,a));return f.x+3*f.y+9*f.z;}
int sortcode(vec3 p){int s=int(p.x<0.)+2*int(p.y<0.)+4*int(p.z<0.);vec3 z=abs(p);int a=0,b=1,c=2,t;float v;if(z.x<z.y){v=z.x;z.x=z.y;z.y=v;t=a;a=b;b=t;}if(z.x<z.z){v=z.x;z.x=z.z;z.z=v;t=a;a=c;c=t;}if(z.y<z.z){t=b;b=c;c=t;}return s+8*(2*a+int(b>c));}
void record(int i,int sym,float k){if(i<3)prefix+=float(sym+1)*(i==0?1.:i==1?128.:16384.);logscale+=log(abs(k));count+=1.;}
'''
def instrument(source):
    def sub(a,b):
        nonlocal source
        if a not in source:raise ValueError(a)
        source=source.replace(a,b)
    sub('float DE(vec3 p){trap=',DIAG+'\nfloat DE(vec3 p){logscale=0.;prefix=0.;count=0.;escaped=false;trap=')
    sub('if(i>=iters||radius>=60.)break;z=2.*clamp(z,-csize,csize)-z;float k=max(psize/max(dot(z,z),1e-30),1.);','if(i>=iters)break;if(radius>=60.){escaped=true;break;}int fc=foldcode(z,csize);z=2.*clamp(z,-csize,csize)-z;float k=max(psize/max(dot(z,z),1e-30),1.);record(i,3*fc+int(k>1.),k);')
    sub('z=sorted(z-offset);','escaped=escaped||radius>=60.;z=sorted(z-offset);')
    sub('z=2.*clamp(z,-1.,1.)-z;float rr=dot(z,z);','int fc=foldcode(z,vec3(1.));z=2.*clamp(z,-1.,1.)-z;float rr=dot(z,z);')
    sub('float k=bscale/clamp(rr,minr2,1.);','float k=bscale/clamp(rr,minr2,1.);record(i,3*fc+(rr<minr2?0:rr<1.?1:2),k);')
    sub('if(rr>1000.)break;','if(rr>1000.){escaped=true;break;}')
    sub('if(other){z.xy=2.*clamp(z.xy,-1.,1.)-z.xy;float k=oscale/clamp(dot(z,z),minr2,1.);','if(other){int fc=foldcode(vec3(z.xy,0.),vec3(1.));z.xy=2.*clamp(z.xy,-1.,1.)-z.xy;float rr=dot(z,z);float k=oscale/clamp(rr,minr2,1.);record(i,3*fc+(rr<minr2?0:rr<1.?1:2),k);')
    sub('else{z=2.*clamp(z,-1.,1.)-z;float k=bscale/clamp(dot(z,z),minr2,1.);','else{int fc=foldcode(z,vec3(1.));z=2.*clamp(z,-1.,1.)-z;float rr=dot(z,z);float k=bscale/clamp(rr,minr2,1.);record(i,3*fc+(rr<minr2?0:rr<1.?1:2),k);')
    sub('if(other){z=rot*sorted(z);float h=.5*(oscale-1.)/oscale*cs.z;','if(other){int sc=sortcode(z);z=rot*sorted(z);float h=.5*(oscale-1.)/oscale*cs.z;record(i,2*sc+int(z.z<h),oscale);')
    sub('if(dot(z,z)>1e6)break;','if(dot(z,z)>1e6){escaped=true;break;}')
    return source
VOLUME='''
out vec4 frag;uniform int n;uniform vec3 center;uniform float halfwidth;
void main(){ivec2 ij=ivec2(gl_FragCoord.xy);vec3 ijk=vec3(ij.x%n,ij.x/n,ij.y);vec3 p=center+halfwidth*(2.*(ijk+.5)/float(n)-1.);float d=DE(p);frag=vec4(d,logscale/max(count,1.),prefix,float(escaped));}
'''
def topology(free):
    lab,b0=ndi.label(free,structure=FACE);_,n=ndi.label(~np.pad(free,1),structure=CORNER)
    b2=n-1;b1=b0+b2-int(euler_number(free,connectivity=1));assert b1>=0
    spans=[]
    for i in range(3):
        a=np.unique(np.take(lab,0,axis=i));b=np.unique(np.take(lab,-1,axis=i));spans.append(bool(np.intersect1d(a[a>0],b[b>0]).size))
    sizes=np.bincount(lab.ravel())[1:]
    return dict(b0=int(b0),b1=int(b1),b2=int(b2),span=sum(spans),free=float(free.mean()),largest=float(sizes.max()/free.size) if sizes.size else 0.)
def check_topology():
    f=np.zeros((9,9,9),bool);f[1:8,1:8,1:8]=1;g=f.copy();g[3:6,3:6,3:6]=0;h=f.copy();h[:,3:6,3:6]=0;j=f.copy();j[4]=0
    for a,expect in [(f,(1,0,0)),(g,(1,0,1)),(h,(1,1,0)),(j,(2,0,0))]:assert tuple(topology(a)[k] for k in ('b0','b1','b2'))==expect

def visual(raw,centers):
    rows=[]
    for i,d in enumerate(centers):
        a=raw[:,i*24:(i+1)*24];t,s=a[:,:,0],a[:,:,1];hit=(s==1)&(t>0);rough=[]
        for k in (1,2,4):
            dif=[]
            for ax in (0,1):
                tt=np.moveaxis(t,ax,0);hh=np.moveaxis(hit,ax,0);mask=hh[k:]&hh[:-k];dif.extend(np.abs(np.log(tt[k:][mask])-np.log(tt[:-k][mask])).tolist())
            rough.append(float(np.mean(dif)) if dif else None)
        rows.append(dict(valid=bool(np.isfinite(d) and d>2e-5),hit=float(hit.mean()),background=float((s==2).mean()),unresolved=float((s==0).mean()),invalid=float((s<0).mean()),zero_hit=float(((s==1)&(t==0)).mean()),roughness=rough))
    vs=[r for r in rows if r['valid']];return dict(poses=rows,valid_count=len(vs),median_hit=float(np.median([r['hit'] for r in vs])) if vs else None,median_background=float(np.median([r['background'] for r in vs])) if vs else None,best_hit=max([r['hit'] for r in vs],default=None),high_coverage_fraction=sum(r['hit']>=.8 for r in vs)/16.)

def run(out,lo,hi,only):
    check_topology();out.mkdir(parents=True,exist_ok=True);gl=GL();progs={};formula=instrument(FORMULA)
    for id,name,title,xk,xn,xs,yk,yn,ys in SLICES:
        if only and name not in only:continue
        start=time.monotonic();rows=[];words=[];p0=dict(BASE[id]);eyes,fs,ups=cameras(id,p0);h=HALF[id]
        if id not in progs:
            head='#version 330 core\n#define KIND '+str('ABCD'.index(id))+'\n';progs[id]=(gl.compile(head+formula+VOLUME),gl.compile(head+FORMULA+SCENE))
        vol,ray=progs[id]
        for y in ys:
            row=[];wrow=[]
            for x in xs:
                p=dict(p0);change(p,xk,x);change(p,yk,y);p.update(center=eyes[0],halfwidth=h)
                def cube(n):return gl.draw(vol,n*n,n,{**p,'n':n}).reshape(n,n,n,4)
                a,b=cube(lo),cube(hi);assert np.isfinite(a).all() and np.isfinite(b).all()
                codes=a[:,:,:,2].astype(np.int32);assert (codes==a[:,:,:,2]).all()
                tlo=topology(a[:,:,:,0]>.08*h);thi=topology(b[:,:,:,0]>.08*h)
                # Volume axes are (reversed world Z,Y,X); store in world X,Y,Z.
                blo=widest(np.ascontiguousarray(a[:,:,:,0]))[::-1]/h;bhi=widest(np.ascontiguousarray(b[:,:,:,0]))[::-1]/h
                assert np.count_nonzero(blo>.08)==tlo['span'] and np.count_nonzero(bhi>.08)==thi['span'];thresholds=[topology(b[:,:,:,0]>v*h) for v in (.04,.08,.12)]
                _,freq=np.unique(codes,return_counts=True);f=freq/freq.sum();dyn=dict(log_expansion=float(a[:,:,:,1].mean()),bailout=float(a[:,:,:,3].mean()),prefix_entropy=float(-np.sum(f*np.log2(f))),prefix_count=len(f))
                p.update(eyes=eyes,forwards=fs,ups=ups,resolution=[24.,16.],mode=2,steps=300);centers=gl.draw(ray,16,1,p)[0,:,0];p['mode']=1;raw=gl.draw(ray,384,16,p)
                row.append(dict(x=x,y=y,dynamics=dyn,topology_lo=tlo,topology_hi=thi,bottleneck_lo=blo.tolist(),bottleneck_hi=bhi.tolist(),thresholds=thresholds,geometry=visual(raw,centers)));wrow.append(codes)
            rows.append(row);words.append(wrow);print(name,'row',len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
        words=np.array(words);edges=[]
        for j,i in itertools.product(range(len(ys)),range(len(xs))):
            for jj,ii in ((j+1,i),(j,i+1)):
                if jj>=len(ys) or ii>=len(xs):continue
                a,b=rows[j][i],rows[jj][ii];edges.append(dict(a=[j,i],b=[jj,ii],prefix_change=float((words[j,i]!=words[jj,ii]).mean()),span_change=abs(a['topology_hi']['span']-b['topology_hi']['span']),free_change=abs(a['topology_hi']['free']-b['topology_hi']['free']),hit_change=abs(a['geometry']['median_hit']-b['geometry']['median_hit']) if a['geometry']['median_hit'] is not None and b['geometry']['median_hit'] is not None else None))
        result=dict(name=name,family=id,xlabel=xn,ylabel=yn,xs=xs,ys=ys,halfwidth=h,lo=lo,hi=hi,rows=rows,edges=edges,seconds=time.monotonic()-start)
        (out/(name+'.json')).write_text(json.dumps(result,allow_nan=False)+'\n');print(name,'done',round(result['seconds'],1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'evidence');ap.add_argument('--lo',type=int,default=24);ap.add_argument('--hi',type=int,default=48);ap.add_argument('--only',nargs='*');a=ap.parse_args();run(a.out,a.lo,a.hi,a.only)
