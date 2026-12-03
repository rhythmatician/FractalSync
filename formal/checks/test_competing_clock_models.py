"""Deterministic, known-truth validation and sensitivity controls for the gate."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from math import cos, hypot, pi, sin, sqrt
from pathlib import Path

import numpy as np

from competing_clock_models import Config, ContrastModel, Validator, validate_tracks, whiten
from persistent_common_clock import DT, TAU, build_tracks, wrap
from run_model_sweeps import configurations
from test_persistent_common_clock import fixture, mode, native_fixture


def augmented(kind, seconds=24, seed=927):
    """Clean/detuned or noisy phases, with true rate used only to generate data."""
    rng=np.random.default_rng(seed)
    rows=[]
    truth=[]
    theta=delta=0.0
    errors=np.zeros(2)
    for i in range(round(seconds/DT)):
        t=(i+1)*DT
        f=0.8+0.12*sin(TAU*t/8) if "drift" in kind else 0.8
        frac={"detune_025":0.0025,"detune_05":0.005,"detune_1":0.01,"detune_2":0.02,
              "detune_neg1":-0.01,"noisy_detune":0.01}.get(kind,0.0)
        if kind=="lock_to_detune" and t>=12:
            frac=0.01
        if kind=="detune_to_lock" and t<12:
            frac=0.01
        theta+=f*DT
        delta+=4*f*frac*DT
        if "noisy" in kind:
            rho=np.exp(-DT/0.3)
            errors=rho*errors+0.025*sqrt(1-rho*rho)*rng.normal(size=2)
        pa,pb=3*theta+0.13+errors[0],4*theta-0.09+delta+errors[1]
        a,b=mode(1,3*f,pa,i),mode(2,4*f*(1+frac),pb,i)
        residual=abs(4*a[1]-3*b[1])/(3*b[1])
        # A generous nomination deliberately retains the hard case. The gate
        # must infer evidence from actual phases, not a provided truth label.
        relations=[[1,2,4,3,residual,TAU*wrap(4*pa-3*pb),0.0]] if residual<=0.02 else []
        rows.append([(i+1)*1024,0,[1+0.2*cos(TAU*theta),0.,0.5],[a,b],relations])
        truth.append((theta,f))
    return rows,[v[0] for v in truth],[v[1] for v in truth]


def native_detune(seconds=24):
    import runtime_core as rc
    from capture_fullrate_cycle_clock import MODE_KEYS,RELATION_KEYS
    bank=rc.CycleBank()
    rows,theta,rates=augmented("detune_1",seconds)
    out=[]
    for row,x in zip(rows,theta):
        a=1+0.8*cos(TAU*3*x+0.13)
        b=1+0.8*cos(TAU*4*1.01*x-0.09)
        bank.observe(row[0],DT,row[1],[("a",a),("b",b)])
        out.append([row[0],row[1],row[2],[[m[k] for k in MODE_KEYS] for m in bank.modes_as_dicts()],
                    [[r[k] for k in RELATION_KEYS] for r in bank.latest_relations()]])
    return out,theta,rates


def mathematical_checks():
    # Whitening must reproduce the inverse of an explicit OU covariance.
    t=np.array([0.,0.2,0.55,0.9,1.7,2.2])
    x=np.column_stack([np.ones(len(t)),t,t*t])
    tau=0.3
    w=whiten(t,x,tau)
    cov=np.exp(-abs(t[:,None]-t[None,:])/tau)
    np.testing.assert_allclose(w.T@w,x.T@np.linalg.solve(cov,x),rtol=1e-12,atol=1e-12)
    # Compare log marginal likelihood against a full covariance integral
    # with a common, broad proper intercept prior (approaches flat prior).
    rng=np.random.default_rng(71)
    for tau in (0.,0.3):
        cfg=replace(Config(),correlation_seconds=tau,min_seconds=0.5,min_turns=0.0)
        model=ContrastModel(cfg)
        ts=np.arange(25)*cfg.block_hops*DT
        y=1.2+0.02*ts+0.015*rng.normal(size=len(ts))
        for i,v in enumerate(y):
            model.add(i*cfg.block_hops,float(v),0.8,2.4)
        cov0=(np.eye(len(ts)) if tau==0 else np.exp(-abs(ts[:,None]-ts[None,:])/tau))*cfg.sigma_turns**2
        # Work in the contrast subspace orthogonal to the whitened intercept;
        # integrate the slope exactly by adding X V X^T to its covariance.
        raw=np.column_stack([np.ones(len(ts)),y,ts-ts.mean(),0.5*(ts-ts.mean())**2])
        white=whiten(ts,raw,tau)
        q,_=np.linalg.qr(white[:,[0]],mode='complete')
        v=q[:,1:].T@white[:,1]
        d=q[:,1:].T@white[:,2:]
        base=np.eye(len(v))*cfg.sigma_turns**2
        def lp(cov):
            return -0.5*(np.linalg.slogdet(cov)[1]+v@np.linalg.solve(cov,v))
        for k,expected in ((1,model.evidence.log_evidence_linear),(2,model.evidence.log_evidence_quadratic)):
            p=np.array([cfg.rate_prior_hz,cfg.acceleration_prior_hz_s][:k])
            a=d[:,:k]*p
            np.testing.assert_allclose(lp(base+a@a.T)-lp(base),expected,rtol=1e-9,atol=1e-9)
        # Constant phase-origin shifts cannot change model evidence.
        other=ContrastModel(cfg)
        for i,v in enumerate(y+11.):
            other.add(i*cfg.block_hops,float(v),0.8,2.4)
        np.testing.assert_allclose(model.evidence.log_evidence_lock_vs_drift,other.evidence.log_evidence_lock_vs_drift,atol=1e-9)
    return True


def row_metrics(rows,track,truth,rates,native):
    any_ticks=sum(bool(cs) for cs in track)
    relevant=[]
    first=None
    for i,cs in enumerate(track):
        keep=[c for c in cs if (not native or (c.key[2:] in ((3,4),(4,3)) and abs(c.rate-rates[i])<=0.10*rates[i]))]
        relevant.append(bool(keep))
        if keep and first is None:
            first=rows[i][0]/48000
    # Separate pre/post transition coverage, not a single aggregate hiding latency.
    late=[i for i,row in enumerate(rows) if row[0]/48000>=12]
    post=sum(relevant[i] for i in late)
    return {"ticks":len(rows),"any_ticks":any_ticks,"relevant_ticks":sum(relevant),
            "first_relevant_seconds":first,"post_12s_relevant_ticks":post,"post_12s_ticks":len(late)}


def run(native=True):
    result={"schema":"competing-clock-model-controls/1","math_checks":mathematical_checks(),"fixtures":{}}
    scenarios=[(k,fixture,False) for k in ("steady","nomination_gap","one_missing","both_missing","drift","step","warp","near_ratio","contradiction","replacement","ambiguous","epoch")]
    scenarios += [(k,augmented,False) for k in ("detune_025","detune_05","detune_1","detune_2","detune_neg1","noisy_steady","noisy_drift","noisy_detune","lock_to_detune","detune_to_lock")]
    if native:
        scenarios += [("native_"+k,lambda name: native_fixture(name.removeprefix("native_")),True) for k in ("steady","drift","shape_change")]
        scenarios += [("native_detune_1",lambda _: native_detune(),True)]
    for name,fn,is_native in scenarios:
        rows,truth,rates=fn(name)
        persistent,_=build_tracks(rows,"persistent")
        values={"baseline":row_metrics(rows,persistent,truth,rates,is_native),"variants":{}}
        for label,cfg in configurations().items():
            track,s,tr=validate_tracks(rows,persistent,cfg,keep_evidence=label=="reference")
            values["variants"][label]={"metrics":row_metrics(rows,track,truth,rates,is_native),"summary":s}
            if label=="reference" and name in ("near_ratio","nomination_gap","epoch","replacement"):
                n=len(rows)//2
                p,_,t=validate_tracks(rows[:n],persistent[:n],cfg,True)
                assert p==track[:n] and t==tr[:n]
        result["fixtures"][name]=values
    r=result["fixtures"]
    for name in ("near_ratio","detune_1","detune_neg1","detune_2"):
        assert r[name]["variants"]["reference"]["metrics"]["any_ticks"]==0,name
    for name in ("steady","drift","nomination_gap"):
        assert r[name]["variants"]["reference"]["metrics"]["relevant_ticks"]>0.5*r[name]["baseline"]["ticks"],name
    assert r["ambiguous"]["variants"]["reference"]["metrics"]["any_ticks"]==0
    result["assertions_passed"]=True
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--no-native",action="store_true")
    a=parser.parse_args()
    r=run(not a.no_native)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    for name,d in r["fixtures"].items():
        print(name,d["baseline"]["relevant_ticks"],[(k,v["metrics"]["relevant_ticks"]) for k,v in d["variants"].items()])
