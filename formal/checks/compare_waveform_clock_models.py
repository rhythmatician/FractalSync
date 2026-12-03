"""Supplied-role evidence-level comparison, separate from native telemetry gate.

Variable projection compares shared and independent local clock trajectories.
The rate range and channel roles are supplied, not inferred. All model choices
use historical fits and matured, disjoint forecast blocks only.
"""
import argparse
from collections import deque
from dataclasses import dataclass
import json
from math import hypot, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from persistent_common_clock import DT, TAU

ORDERS=(3,4)
K=3
RATE_BOUNDS=(0.5,1.10)
SLOPE_BOUNDS=(-0.14,0.14)
CURVATURE_BOUNDS=(-0.12,0.12)
TRAIN=round(3.0/DT)
STRIDE=round(0.512/DT)
HORIZON=round(0.256/DT)


def design(t,order,x):
    phase=TAU*order*(x[0]*t+0.5*x[1]*t*t+(x[2]*t**3/6 if len(x)==3 else 0))
    a=np.column_stack([np.ones(len(t)),*[fn(k*phase) for k in range(1,K+1) for fn in (np.cos,np.sin)]])
    return a,phase


def profile(t,y,order,x,need_cov=False):
    a,phase=design(t,order,x)
    beta=np.linalg.lstsq(a,y,rcond=None)[0]
    residual=y-a@beta
    err=float(residual@residual)
    covariance=None
    if need_cov:
        # Profiled Jacobian: remove waveform-coefficient nuisance directions.
        d=sum(k*(-beta[2*k-1]*np.sin(k*phase)+beta[2*k]*np.cos(k*phase)) for k in range(1,K+1))*TAU*order
        j=np.column_stack([d*t,0.5*d*t*t]+([d*t**3/6] if len(x)==3 else []))
        j-=a@np.linalg.lstsq(a,j,rcond=None)[0]
        noise=max(0.01**2,err/max(1,len(t)-a.shape[1]-len(x)))
        # Deliberate uncertainty inflation for correlated evidence; conditional
        # local curvature approximation, not a validated confidence interval.
        info=j.T@j
        if np.linalg.cond(info)<1e8:
            covariance=4*noise*np.linalg.inv(info)
    total=float(beta[1:]@beta[1:])
    fundamental=float(beta[1:3]@beta[1:3])/max(total,1e-12)
    return err,beta,covariance,fundamental


def fit(t,y,orders,previous=None,cubic=False):
    scale=np.maximum(y.var(axis=0),0.02**2)
    def objective(x):
        f,a=x[:2]
        if cubic:
            rates=f+a*t+0.5*x[2]*t*t
            if rates.min()<0.2 or rates.max()>1.5:
                return 1e12
        elif min(f+a*t[0],f)<0.2 or max(f+a*t[0],f)>1.5:
            return 1e12
        return sum(profile(t,y[:,j],order,x)[0]/scale[j] for j,order in enumerate(orders))
    # Bounded coarse search and local refinement; no true frequency or slope.
    bounds=[RATE_BOUNDS,SLOPE_BOUNDS]+([CURVATURE_BOUNDS] if cubic else [])
    seeds=[np.array([f,a]) for f in np.linspace(*RATE_BOUNDS,11) for a in np.linspace(*SLOPE_BOUNDS,7)]
    if cubic:
        seeds=[np.r_[x,b] for x in seeds for b in (-0.08,0.0,0.08)]
    if previous is not None:
        d=STRIDE*DT
        seed=[previous[0]+previous[1]*d,previous[1]]
        if cubic:
            seed=[seed[0]+0.5*previous[2]*d*d,seed[1]+previous[2]*d,previous[2]]
        seeds.append(np.clip(seed,[b[0] for b in bounds],[b[1] for b in bounds]))
    starts=sorted(seeds,key=objective)[:3]
    fits=[minimize(objective,x,method="L-BFGS-B",bounds=bounds,
                   options={"maxiter":45,"ftol":1e-11}) for x in starts]
    best=min(fits,key=lambda x:x.fun)
    x=best.x
    details=[profile(t,y[:,j],order,x,True) for j,order in enumerate(orders)]
    return x,details


def predict(t,x,details,orders):
    return np.column_stack([design(t,order,x)[0]@d[1] for d,order in zip(details,orders)])


def fixture(name,seconds=24,seed=43):
    rng=np.random.default_rng(seed)
    t=np.arange(round(seconds/DT))*DT
    f=np.full(len(t),0.8)
    if "drift" in name:
        f+=0.12*np.sin(TAU*t/8)
    if name=="step":
        f[t>=12]=1.0
    detune=np.zeros(len(t))
    if "detune" in name:
        detune[:]=0.01
    if name=="lock_to_detune":
        detune[t<12]=0
    if name=="detune_to_lock":
        detune[t>=12]=0
    theta=np.cumsum(f)*DT
    theta_b=np.cumsum(f*(1+detune))*DT
    phi=TAU*np.column_stack([3*theta+0.13,4*theta_b-0.09])
    y=1+0.65*np.cos(phi)+0.17*np.cos(2*phi+0.3)+0.09*np.cos(3*phi-0.8)
    if "shape" in name:
        y[t>=12,0]=1+0.65*np.cos(phi[t>=12,0])+0.17*np.cos(2*phi[t>=12,0]+1.5)+0.09*np.cos(3*phi[t>=12,0]+0.8)
    if "noisy" in name:
        y+=0.035*rng.normal(size=y.shape)
    if name=="weak_fundamental":
        y=1+0.65*np.cos(2*phi)
    if name=="noise":
        y=1+0.1*rng.normal(size=y.shape)
    return t,y,f,f*(1+detune)


def replay(t,y,cubic=False,average_rate=False):
    past_scores=deque(maxlen=6)
    results=[]
    previous=[None,None,None]
    for i in range(TRAIN-1,len(t)-HORIZON,STRIDE):
        train=y[i-TRAIN+1:i+1]
        x=t[i-TRAIN+1:i+1]-t[i]
        future_t=t[i+1:i+HORIZON+1]-t[i]
        # All fits and gate conditions precede future scoring.
        joint,jd=fit(x,train,ORDERS,previous[0],cubic)
        a,ad=fit(x,train[:,[0]],ORDERS[:1],previous[1],cubic)
        b,bd=fit(x,train[:,[1]],ORDERS[1:],previous[2],cubic)
        previous=[joint,a,b]
        cov_a,cov_b=ad[0][2],bd[0][2]
        g=np.array([1.0,0.5*x[0] if average_rate else 0.0]+([x[0]**2/6 if average_rate else 0.0] if cubic else []))
        fa,fb=float(g@a),float(g@b)
        equivalence=None if cov_a is None or cov_b is None else (abs(fa-fb)+1.645*sqrt(g@(cov_a+cov_b)@g))/((fa+fb)/2)
        eligible=(equivalence is not None and equivalence<=0.005 and min(ad[0][3],bd[0][3])>=0.1)
        recent=np.array(past_scores)
        predictive=(len(recent)>=3 and recent[:,0].mean()<=1.1*recent[:,1].mean()+0.0004 and
                    recent[:,0].mean()<=0.8*recent[:,2].mean())
        decision=bool(eligible and predictive)
        pred_shared=predict(future_t,joint,jd,ORDERS)
        pred_ind=np.column_stack([predict(future_t,a,ad,ORDERS[:1])[:,0],predict(future_t,b,bd,ORDERS[1:])[:,0]])
        pred_mean=train.mean(axis=0)
        actual=y[i+1:i+HORIZON+1]
        # Scores become available before the following origin (STRIDE>HORIZON).
        losses=[float(np.mean((actual-v)**2)) for v in (pred_shared,pred_ind,pred_mean)]
        past_scores.append(losses)
        results.append({"origin":i,"time":float(t[i]),"shared":joint.tolist(),"independent":[a.tolist(),b.tolist()],
                        "equivalence_bound":equivalence,"fundamental":[ad[0][3],bd[0][3]],
                        "accepted":decision,"losses":losses})
    return results


def run(names=None,cubic=False,average_rate=False):
    out={"schema":"supplied-role-waveform-clock-comparison/1","settings":{"orders":ORDERS,"train_hops":TRAIN,"stride_hops":STRIDE,"forecast_hops":HORIZON,"rate_bounds":RATE_BOUNDS,"slope_bounds":SLOPE_BOUNDS,"harmonics":K,"cubic":cubic,"average_rate":average_rate},"fixtures":{}}
    names=names or ("steady","drift","step","detune","noisy_steady","noisy_detune","shape_change","shape_drift","lock_to_detune","detune_to_lock","weak_fundamental","noise")
    for name in names:
        t,y,fa,fb=fixture(name)
        records=replay(t,y,cubic,average_rate)
        post=[r for r in records if r["time"]>=12]
        summary={"origins":len(records),"accepted":sum(r["accepted"] for r in records),
                 "post_12s_accepted":sum(r["accepted"] for r in post),"post_12s_origins":len(post),
                 "rmse":[float(x) for x in np.sqrt(np.mean([r["losses"] for r in records],axis=0))],
                 "shared_rate_rmse":float(sqrt(np.mean([(r["shared"][0]-fa[r["origin"]])**2 for r in records]))),
                 "independent_rate_rmse":[float(sqrt(np.mean([(r["independent"][j][0]-f[r["origin"]])**2 for r in records]))) for j,f in enumerate((fa,fb))],
                 "median_bound":float(np.median([r["equivalence_bound"] for r in records if r["equivalence_bound"] is not None])) if any(r["equivalence_bound"] is not None for r in records) else None}
        out["fixtures"][name]={"summary":summary,"records":records}
        print(name,summary,flush=True)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--fixture",action="append")
    p.add_argument("--cubic",action="store_true")
    p.add_argument("--average-rate",action="store_true")
    a=p.parse_args()
    out=run(a.fixture,a.cubic,a.average_rate)
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
