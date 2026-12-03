"""Exact single-reflection, inverted, regular fixed-branch return chart for D.
SPDX-License-Identifier: GPL-3.0-only. Mathematical formula + float64 illustration.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from atlas import BASE
HERE=Path(__file__).resolve().parent

def chart(cx,size,sign=1):
    """Hold C_y,C_z and fold dimensions fixed. Forward angle in (0,2*pi)."""
    p=BASE['D'];cs=np.array(p['csize']);C=np.array(p['pc']);rho=np.linalg.norm(C[1:]);a=rho*rho;b=(2*sign*cs[0]-cx)**2
    lo=np.ones_like(cx);hi=np.full_like(cx,2.)
    def H(k):return k*(a/(k-1)**2+b/(k+1)**2)
    while np.any(H(hi)>size):hi=np.where(H(hi)>size,hi*2,hi)
    for _ in range(60):
        mid=(lo+hi)/2;mask=H(mid)>size;lo=np.where(mask,mid,lo);hi=np.where(mask,hi,mid)
    k=(lo+hi)/2;theta=2*np.arctan2(rho/(k-1),(2*sign*cs[0]-cx)/(k+1))
    bound=np.maximum(1-sign*cx/cs[0],1+max(abs(C[1:])/cs[1:]));valid=k>bound
    return k,theta,valid

def inverse(k,theta,sign=1):
    p=BASE['D'];cs=np.array(p['csize']);C=np.array(p['pc']);rho=np.linalg.norm(C[1:]);v=rho/(k-1)
    return 2*sign*cs[0]-(k+1)*v/np.tan(theta/2),k*v*v/np.sin(theta/2)**2

def main():
    p=BASE['D'];c=p['pc'];size=p['psize'];xs=np.linspace(1.35,2.6,501);ys=np.linspace(.45,2,501);X,Y=np.meshgrid(xs,ys);k,t,valid=chart(X,Y);x2,y2=inverse(k,t)
    print('roundtrip max',np.max(abs(x2-X)),np.max(abs(y2-Y)),'valid fraction',valid.mean())
    assert np.max(abs(x2-X))<1e-10 and np.max(abs(y2-Y))<1e-10
    k0,t0,v0=chart(np.array(c[0]),np.array(size));assert v0
    s=-np.log(k);theta=-np.degrees(t)
    fine=HERE/'evidence'/'D_grid_fine.json';fig,axs=plt.subplots(1,3,figsize=(15,4.7),layout='constrained')
    for ax,z,label,cm in [(axs[0],s,'Inverse log scale','viridis'),(axs[1],theta,'Signed inverse rotation (degrees)','coolwarm')]:
        im=ax.pcolormesh(xs,ys,np.where(valid,z,np.nan),shading='auto',cmap=cm);fig.colorbar(im,ax=ax,label=label);ax.contour(xs,ys,valid,[.5],colors='black',linewidths=.9);ax.plot(c[0],size,'*',ms=12,color='#ffc45d',markeredgecolor='#333');ax.set(xlabel='Julia constant X',ylabel='Inversion size',title=label)
    ax=axs[2];ax.scatter(theta[valid][::20],s[valid][::20],s=2,alpha=.3,c='#617e9f',label='Admissible branch');ax.plot(-np.degrees(t0),-np.log(k0),'*',ms=13,c='#ffc45d',markeredgecolor='#333',label='Reference');ax.set(xlabel='Signed inverse rotation (degrees)',ylabel='Inverse log scale',title='Exact chart image');ax.legend(loc='best',fontsize=8)
    if fine.exists():
        a=json.loads(fine.read_text());x,y=np.meshgrid(a['xs'],a['ys']);kf,tf,ok=chart(x,y);b=np.array([[max(np.minimum(c['bottleneck_lo'],c['bottleneck_hi'])) for c in r] for r in a['rows']]);ax.scatter(-np.degrees(tf[ok&(b>.08)]),-np.log(kf[ok&(b>.08)]),s=8,c='#243c2a',label='Sampled spanning proxy > .08');ax.legend(fontsize=8)
    fig.suptitle('D: exact native inverse-return controls on the +X single-reflection branch\nTransverse Julia constant fixed; blank = branch inadmissible; not a validated visual-effect map',fontsize=13);fig.savefig(HERE/'D_native_effect_chart.png',dpi=180)
    result=dict(k=float(k0),inverse_scale=float(1/k0),inverse_log_scale=float(-np.log(k0)),inverse_angle_degrees=float(-np.degrees(t0)),admissible_fraction=float(valid.mean()),max_cx_error=float(np.max(abs(x2-X))),max_size_error=float(np.max(abs(y2-Y))),range_inverse_scale=[float(np.min(1/k[valid])),float(np.max(1/k[valid]))],range_angle=[float(np.min(theta[valid])),float(np.max(theta[valid]))]);(HERE/'evidence'/'effect_chart.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
