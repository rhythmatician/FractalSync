"""Analytic strict period-one branch admissibility for D (outside numeric guard).
On each branch k>1, H(k)=k*(a/(k-1)^2+b/(k+1)^2) is decreasing.
A regular repelling fixed point exists iff Size < H(max(1, all fold bounds)).
Exact real-arithmetic condition; evaluated in float64 for figures.
"""
import itertools,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from atlas import BASE
HERE=Path(__file__).resolve().parent
STATES=np.array(list(itertools.product((-1,0,1),repeat=3)))

def thresholds(C,cs):
    C=np.asarray(C,float);cs=np.asarray(cs,float);out=[]
    for s in STATES:
        inside=s==0
        a=np.sum(np.where(inside,C*C,0),axis=-1)
        b=np.sum(np.where(inside,0,(2*s*cs-C)**2),axis=-1)
        l=np.maximum(1.,np.max(np.where(inside,1+abs(C)/cs,1-s*C/cs),axis=-1))
        with np.errstate(divide='ignore',invalid='ignore'):
            h=l*(a/(l-1)**2+b/(l+1)**2)
        h=np.where(l==1.,np.where(a>0,np.inf,b/4),h)
        out.append(h)
    return np.stack(out,axis=-1)

def main():
    base=BASE['D'];cs=base['csize'];c=np.array(base['pc']);size=base['psize']
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');cmap=plt.get_cmap('viridis',28);norm=BoundaryNorm(np.arange(-.5,28.5),28)
    for ax,name,xx,yy in [(axes[0],'D_grid',np.linspace(1.35,2.6,901),np.linspace(.45,2,901)),(axes[1],'D_julia',np.linspace(-.7,.65,901),np.linspace(-.8,.65,901))]:
        X,Y=np.meshgrid(xx,yy);C=np.broadcast_to(c,X.shape+(3,)).copy()
        if name=='D_grid':C[:,:,0]=X;S=Y;ax.set(xlabel='Julia constant X',ylabel='Inversion size')
        else:C[:,:,1]=X;C[:,:,2]=Y;S=np.full_like(X,size);ax.set(xlabel='Julia constant Y',ylabel='Julia constant Z')
        H=thresholds(C,cs);count=np.sum(S[:,:,None]<H,axis=-1);im=ax.pcolormesh(xx,yy,count,shading='auto',cmap=cmap,norm=norm)
        # Each black curve is a fixed-branch admissibility boundary, not a pixel proxy.
        for j in range(27):
            a=np.where(np.isfinite(H[:,:,j]),H[:,:,j]-S,np.nan)
            if np.nanmin(a)<0<np.nanmax(a):ax.contour(xx,yy,a,[0],colors='white',linewidths=.55,alpha=.85)
        ax.set_title(name.replace('_',' '));ax.plot(c[0] if name=='D_grid' else c[1],size if name=='D_grid' else c[2],'*',ms=11,color='#ffdc77',markeredgecolor='#353535')
        coarse=json.loads((HERE/'evidence'/f'{name}_returns.json').read_text());x,y=np.meshgrid(coarse['xs'],coarse['ys']);cc=np.broadcast_to(c,x.shape+(3,)).copy()
        if name=='D_grid':cc[:,:,0]=x;ss=y
        else:cc[:,:,1]=x;cc[:,:,2]=y;ss=np.full_like(x,size)
        pred=(ss[:,:,None]<thresholds(cc,cs)).sum(axis=-1);actual=np.array([[len(z['period1']) for z in row] for row in coarse['rows']]);assert np.array_equal(pred,actual),(name,pred,actual)
        print(name,'range',count.min(),count.max(),'coarse agreement',pred.size)
    fig.colorbar(im,ax=axes,label='Admissible regular repelling fixed branches',ticks=np.arange(0,28,3));fig.suptitle('D: analytic period-one admissibility loci (finite regular branches)\nWhite: exact implicit boundary equations sampled numerically; gold: #347 reference',fontsize=13)
    fig.savefig(HERE/'D_analytic_fixed_locus.png',dpi=180)
if __name__=='__main__':main()
