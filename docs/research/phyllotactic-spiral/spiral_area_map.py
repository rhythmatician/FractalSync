import numpy as np, math
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from pathlib import Path
out=Path(__file__).resolve().parent / 'output'; out.mkdir(exist_ok=True);a=.8;gamma=.5
# near-r=1 logarithmic ruler; 2001 angles, 620 density rows.
x=np.linspace(0,180,2001);ang=np.deg2rad(x);y=np.linspace(.40,4.5,620);s=10**(-y);r=np.exp(-s);q=gamma*np.sqrt(-np.expm1(-2*s));tau=q/(1-q)
# Compute exact minimizing recurrence for sampled parameters.  A row is finished
# when tanh(ms/2) exceeds its largest current minimum, because later m increase this bound.
best=np.ones((len(s),len(x)));win=np.zeros(best.shape,np.int32);last=0
for m in range(1,20001):
    z=np.tanh(m*s/2);active=np.flatnonzero(z*z<=best.max(axis=1));
    if not len(active):break
    v=z[active,None]**2+a*a*(1-z[active,None]**2)*np.sin(m*ang[None,:]/2)**2
    old=best[active];mask=v<old;best[active]=np.minimum(old,v);w=win[active];w[mask]=m;win[active]=w;last=m
print('verified finite stopping index',last,'grid',best.size,'max winner',win.max())
gap=np.sqrt(best)/tau[:,None]-1
plt.style.use('dark_background');fig,ax=plt.subplots(figsize=(11,6.0),dpi=175);fig.patch.set_facecolor('#11151b');ax.set_facecolor('#11151b')
im=ax.pcolormesh(x,y,np.clip(gap,-1,1),cmap='RdBu',shading='auto',vmin=-1,vmax=1)
ax.contour(x,y,gap,levels=[0],colors=['white'],linewidths=.48)
phi=180*(3-np.sqrt(5));ax.axvline(phi,color='#f7c45e',linestyle='--',linewidth=1.0)
ax.set(title='Area-normalized spiral packing: contact resonances across scales',xlabel='Twist per spiral step θ (degrees)',ylabel='Density depth  −log₁₀(−ln r)');ax.xaxis.set_major_locator(MultipleLocator(30));ax.set_ylim(y[0],y[-1]);ax.set_xlim(0,180)
cb=fig.colorbar(im,ax=ax,pad=.02);cb.set_label('Normalized enclosure margin  min fₘ / τ(r) − 1')
ax.text(3,.5,'Blue: separated  •  Red: overlapping enclosures',fontsize=9,color='white',bbox={'facecolor':'#11151b','edgecolor':'none','alpha':.8})
ax.text(phi-2,4.37,'Golden angle',color='#f7c45e',ha='right',fontsize=9,bbox={'facecolor':'#11151b','edgecolor':'none','alpha':.85})
# right side show r values on secondary y-axis, not linear r.
fig.subplots_adjust(left=.09,right=.88,bottom=.13,top=.90);fig.savefig(out/'spiral_area_normalized_map.png',facecolor=fig.get_facecolor());plt.close(fig)
for rr in [.85,.95,.99,.999,.9999,.99999]:
    ss=-math.log(rr);m=np.arange(1,20000);z=np.tanh(m*ss/2);f=np.sqrt(z*z+a*a*(1-z*z)*np.sin(m*np.deg2rad(phi)/2)**2);qq=gamma*np.sqrt(1-rr*rr);tt=qq/(1-qq);ix=np.argmin(f);print(rr,'q',qq,'m',m[ix],'normalized gap',f[ix]/tt-1,'open angle fraction at nearest grid density',np.mean(gap[np.argmin(np.abs(s-ss))]>0))
