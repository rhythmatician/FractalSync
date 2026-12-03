import numpy as np
from scipy.optimize import brentq
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MultipleLocator
from pathlib import Path
out=Path(__file__).resolve().parent / 'output'; out.mkdir(exist_ok=True)
a=.8; h=.6; tau=.24
ang=np.linspace(0,np.pi,1001); r=np.linspace(.50,.98,650)
s=-np.log(r)[:,None]; theta=ang[None,:]
M=120
mn=np.ones((len(r),len(ang))); win=np.zeros(mn.shape,int)
for m in range(1,M+1):
    w=np.tanh(m*s/2)**2+a*a/np.cosh(m*s/2)**2*np.sin(m*theta/2)**2
    mask=w<mn; mn[mask]=w[mask]; win[mask]=m
D=np.sqrt(mn)-tau
# exact first contact for given angle
print('M',M)
def critical(theta):
    best=(1.,None)
    for m in range(1,2001):
        b=a*a*np.sin(m*theta/2)**2
        if b<tau*tau:
            r0=np.exp(-2/m*np.arccosh(np.sqrt((1-b)/(1-tau*tau))))
            if r0<best[0]: best=(r0,m)
        # no later m can beat best
        if np.exp(-2*np.arctanh(tau)/(m+1))>=best[0]: break
    return best
for deg in [0,60,72,90,120,137.50776405,144,150,180]: print(deg,critical(np.deg2rad(deg)))
# plotting
plt.style.use('dark_background')
fig, ax=plt.subplots(figsize=(10,5.2),dpi=175)
fig.patch.set_facecolor('#11151b'); ax.set_facecolor('#11151b')
im=ax.pcolormesh(np.rad2deg(ang),r,D,cmap='RdBu',shading='auto',vmin=-tau,vmax=tau)
ax.contour(np.rad2deg(ang),r,D,levels=[0],colors=['white'],linewidths=.85)
phi=180*(3-np.sqrt(5)); rc,m=critical(np.deg2rad(phi));ax.axvline(phi,ls='--',lw=1,color='#f7c45e');ax.plot(phi,rc,'o',ms=5,color='#f7c45e');ax.annotate(f'Golden angle\nfirst contact r = {rc:.3f} (m = {m})',(phi,rc),xytext=(89,.65),color='#f7c45e',arrowprops={'arrowstyle':'->','color':'#f7c45e'},fontsize=9)
ax.set(title='Spiral offspring: exact sibling-ball contact map',xlabel='Twist per spiral step θ (degrees)',ylabel='Scale ratio r');ax.set_xlim(0,180); ax.xaxis.set_major_locator(MultipleLocator(30));ax.set_ylim(.5,.98)
cbar=fig.colorbar(im,ax=ax,pad=.02);cbar.set_label('Minimum normalized gap  min fₘ − τ')
ax.text(3,.51,'Blue: separated  •  Red: intersecting  •  White: first contact',fontsize=9)
fig.tight_layout();fig.savefig(out/'spiral_contact_map.png',facecolor=fig.get_facecolor());plt.close(fig)
print('fraction overlap',np.mean(D<=0))
# candidate comparison: active branch pairs with r for a few params
for rr,deg in [(.75,137.507764),(.85,137.507764),(.92,137.507764),(.85,120),(.85,90),(.85,72)]:
    m=np.arange(1,80);ss=-np.log(rr);f=np.sqrt(np.tanh(m*ss/2)**2+a*a/np.cosh(m*ss/2)**2*np.sin(m*np.deg2rad(deg)/2)**2);i=np.argmin(f);print(rr,deg,'m',m[i],'gap',f[i]-tau,'contact offsets',m[f<=tau])
