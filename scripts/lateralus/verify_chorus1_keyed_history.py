"""Independent NumPy replay of historical 39186/39250/39337 source operations.

Generates a synthetic probe; the requested time-varying gains are an explicit
extension of the historical constants, not a claim about a historical performance.
"""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
n=11000
t=np.arange(n)/60
bands=np.column_stack((.5+.1*np.sin(np.arange(n)*.03),np.full(n,.2),np.full(n,.4)))
filt=np.zeros((n,2))
for k in range(1,n):
    filt[k]=filt[k-1]+.1*(bands[k,[0,2]]-filt[k-1])
def ease(x):
    u=np.clip(x,0,1)
    return u**4*(35+u*(-84+u*(70-20*u)))
def key(t,a,b):
    return np.interp(t,[150.,171.],[a,b])
def old(i):
    w=ease((t[i]-155.84)/.8)*(1-ease((t[i]-166.2)/.8))
    c0=complex(-.6942364732799464,.3690863564258329)
    orb=np.exp(.58j*(t[i]-155.84))
    def drift(o,l,h): return w*(o*orb+l*(filt[i,0]-.48)+1j*h*(filt[i,1]-.34))
    original=c0+drift(.00016*.44,.00016*.42,.00016*.32)
    edited=c0+drift(key(t[i],.00016*.44,.00016*.88),key(t[i],.00016*.42,.00016*.84),key(t[i],.00016*.32,.00016*.64))
    def prod(c):
        z=c; p=np.ones(len(c),complex)
        for _ in range(10): p*=2*z;z=z*z+c
        return p
    reference=prod(np.array([c0]))[0]
    po=prod(original)/reference;pn=prod(edited)/reference
    def zoom(p,g):return 390*np.exp(w*np.log(np.clip(np.abs(p),.9,1.1)))*(1+g*.3*w)
    return np.column_stack(((edited-original).real,(edited-original).imag,zoom(pn,key(t[i],.045,.2))-zoom(po,.045),w*(np.clip(np.angle(pn),-.12,.12)-np.clip(np.angle(po),-.12,.12))))
changes=np.zeros((n,4))
i=np.arange(9201,9351);i=i[t[i]<155.84]
w=ease((t[i]-153.35)/.65);orb=np.exp(.58j*(t[i]-155.84))
delta=w*((key(t[i],.00008*.44,.00008*.88)-.00008*.44)*orb+(key(t[i],.00008*.42,.00008*.84)-.00008*.42)*(filt[i,0]-.48)+1j*(key(t[i],.00008*.32,.00008*.64)-.00008*.32)*(filt[i,1]-.34))
changes[i,0]=delta.real;changes[i,1]=delta.imag
i=np.arange(9351,10020);changes[i]=old(i)
out=[]
for i in range(9201,10248):
    x=(t[i]-(ease((t[i]-166.2)/4.6) if t[i]>=166.2 else 0))*60
    a=int(np.floor(x));f=x-a
    out.append((changes[a]*(1-f)+changes[a+1]*f).tolist())
path=ROOT/'docs/research/lateralus/chorus1-keyed-synthetic-probe.json'
path.write_text(json.dumps({'origin':'historical session commands 39186, 39250, 39337; synthetic varying gains','first_frame':9201,'deltas':out},separators=(',',':'))+'\n')
print('wrote',path,'frames',len(out))
