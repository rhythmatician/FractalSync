"""Finite period-1/2 repelling-return search for D's outer fold/inversion map.
GPL-3.0-only research; float64 candidates, NOT interval-certified enumeration.
"""
import itertools,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from atlas import BASE,SLICES,change

HERE=Path(__file__).resolve().parent
STATES=np.array(list(itertools.product((-1,0,1),repeat=3)))
WORDS=np.array(list(itertools.product(range(54),repeat=2)))

def similarity(Q,t):
    M=np.eye(5);M[0,1:4]=2*Q.T@t;M[0,4]=t@t;M[1:4,1:4]=Q;M[1:4,4]=t;return M

def branches(p):
    cs=np.array(p['csize']); C=np.array(p['pc']); K=p['psize'];I=np.zeros((5,5));I[0,4]=K;I[1:4,1:4]=np.eye(3);I[4,0]=1/K
    T=similarity(np.eye(3),C); matrices=[]
    for s in STATES:
        Q=np.diag(np.where(s==0,1.,-1.));F=similarity(Q,2*s*cs)
        matrices.extend([T@F,T@I@F])
    return np.array(matrices)

def step(x,p):
    cs=np.array(p['csize']);C=np.array(p['pc']);K=p['psize']
    s=np.where(x<-cs,-1,np.where(x>cs,1,0));q=np.where(s==0,1.,-1.)
    y=q*x+2*s*cs; r2=y@y; inv=r2<K
    margin=min(float(np.min(abs(abs(x)-cs))),abs(r2-K),60-max(abs(x)),r2-1e-30 if inv else 1.)
    if inv:
        if r2<=1e-30:return None
        k=K/r2;Q=(np.eye(3)-2*np.outer(y,y)/r2)@np.diag(q)
    else:k=1.;Q=np.diag(q)
    code=int(((s+1)*[9,3,1]).sum()*2+int(inv))
    return k*y+C,k,Q,code,margin

def validate(x,word,p):
    z=x.copy();mult=1.;Q=np.eye(3);margin=math.inf;points=[]
    for w in word:
        points.append(z.tolist());v=step(z,p)
        if v is None:return None
        z,k,q,b,m=v
        if b!=w or m<=1e-7:return None
        margin=min(margin,m);mult*=k;Q=q@Q
    error=float(np.linalg.norm(z-x))
    if error>1e-7*(1+np.linalg.norm(x)) or not mult>1+1e-7:return None
    if len(word)==2 and np.linalg.norm(np.array(points[1])-x)<1e-6:return None
    proper=np.linalg.det(Q)>0
    return dict(word=list(map(int,word)),points=points,multiplier=float(mult),log_scale=float(math.log(mult)),orientation_preserving=bool(proper),rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(Q)-1)/2,-1,1)))) if proper else None,residual=error,margin=float(margin))

def eig_roots(M,words,p):
    vals,vecs=np.linalg.eig(M);out=[]
    for i,j in np.argwhere((abs(vals.imag)<1e-9)&(vals.real>1e-12)&(vals.real<1-1e-7)):
        v=vecs[i,:,j];
        if abs(v[-1])<1e-12:continue
        v=v/v[-1]
        if max(abs(v.imag))>1e-7:continue
        v=v.real;x=v[1:4]
        if abs(v[0]-x@x)>1e-6*(1+x@x):continue
        hit=validate(x,words[i],p)
        if hit is None:continue
        # Check eigenvalue-derived conformal multiplier too.
        if abs(vals[i,j].real*hit['multiplier']-1)>1e-5:continue
        if any(min(np.linalg.norm(x-np.array(y)) for y in h['points'])<1e-6 for h in out):continue
        out.append(hit)
    return out

def scalar_fixed(p):
    cs=np.array(p['csize']);C=np.array(p['pc']);K=p['psize'];out=[]
    for i,s in enumerate(STATES):
        q=np.where(s==0,1.,-1.);t=2*s*cs
        a=float(np.sum(C[s==0]**2));b=float(np.sum((t[s!=0]-C[s!=0])**2))
        def f(k):return k*(a/(k-1)**2+b/(k+1)**2)-K
        lo=1+1e-10
        if f(lo)<=0:continue
        hi=2.
        while f(hi)>0:hi*=2
        k=brentq(f,lo,hi,xtol=1e-13);x=(k*t+C)/(1-k*q)
        hit=validate(x,[2*i+1],p)
        if hit is not None:out.append(hit)
    return out

def calculate(p):
    M=branches(p);w1=np.arange(54)[:,None];w2=WORDS[WORDS[:,0]<=WORDS[:,1]]
    fixed=eig_roots(M,w1,p);check=scalar_fixed(p)
    assert len(fixed)==len(check) and all(any(np.linalg.norm(np.array(h['points'][0])-np.array(g['points'][0]))<1e-6 for g in fixed) for h in check)
    pairs=eig_roots(M[w2[:,1]]@M[w2[:,0]],w2,p)
    return dict(period1=fixed,period2=pairs)

def main():
    out=HERE/'evidence';out.mkdir(exist_ok=True)
    for id,name,title,xk,xn,xs,yk,yn,ys in SLICES:
        if id!='D':continue
        rows=[];start=time.monotonic()
        for y in ys:
            row=[]
            for x in xs:
                p=dict(BASE[id]);change(p,xk,x);change(p,yk,y);row.append(calculate(p))
            rows.append(row)
        (out/(name+'_returns.json')).write_text(json.dumps(dict(name=name,xs=xs,ys=ys,rows=rows),allow_nan=False)+'\n');print(name,'returns',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
