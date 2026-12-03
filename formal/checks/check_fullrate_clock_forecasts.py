"""Offline, prequential forecast comparison on full-rate native telemetry.

Only the canonical Rust capture supplies modes/evidence. These research
predictors are not production estimators. Forecast errors are amplitude units.
"""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from persistent_common_clock import DT, TAU, build_tracks, eligible, section

HALF_LIFE = 6.0
DECAY = math.log(2)*DT/HALF_LIFE
HYP_MODELS = ("one", "three", "residual")
POLICIES = ("single", "strict", "coast", "persistent", "anchor")


def load(path):
    with gzip.open(path, "rt") as f:
        header = json.loads(next(f))
        if header["schema"] != "fullrate-cycle-clock/1":
            raise ValueError("unsupported capture")
        if header["canonical_sample_rate"] != 48000 or header["canonical_hop_length"] != 1024:
            raise ValueError("noncanonical capture")
        rows = [json.loads(line) for line in f]
    footer = rows.pop()
    if footer["tick_count"] != len(rows) or footer["last_sample"] != rows[-1][0]:
        raise ValueError("incomplete capture")
    if any(b[0]-a[0] != 1024 or b[1] != a[1] for a,b in zip(rows, rows[1:])):
        raise ValueError("nonuniform or discontinuous capture")
    return header, rows


@dataclass(frozen=True)
class Single:
    uid: int
    key: tuple
    phase: float
    rate: float
    support: str = "direct"

    def project(self, seconds):
        # Actual native CycleMode.phase_at is first-order, with constant rate.
        return (self.phase + self.rate*seconds) % 1, 0.0


def singles(rows):
    tracks, active, uid = [], {}, 0
    epoch = None
    for row in rows:
        if epoch != row[1]:
            active = {}
            epoch = row[1]
        nxt = {}
        for m in row[3]:
            if eligible(m):
                if m[0] not in active:
                    active[m[0]] = uid
                    uid += 1
                nxt[m[0]] = active[m[0]]
        tracks.append([Single(nxt[m[0]], (m[0],), m[2]/TAU % 1, m[1])
                       for m in row[3] if m[0] in nxt])
        active = nxt
    return tracks


class Score:
    def __init__(self):
        self.last = -1
        self.w = self.err = self.base = 0.0
        self.n = 0

    def update(self, i, pred, base, actual):
        d = math.exp(-DECAY*(i-self.last)) if self.n else 0.0
        self.w = d*self.w+1
        self.err = d*self.err+(pred-actual)**2
        self.base = d*self.base+(base-actual)**2
        self.last = i
        self.n += 1

    def ready(self, i):
        return (self.n*DT >= 0.60 and self.w*math.exp(-DECAY*(i-self.last))*DT >= 0.40)

    def ratio(self, i):
        if self.ready(i) and self.base > 1e-10:
            return self.err/self.base
        return math.inf


class Ridge:
    def __init__(self, dim, targets=1):
        self.g = np.zeros((dim,dim))
        self.b = np.zeros((dim,targets))
        self.w = 0.0
        self.bins = np.zeros(8)
        self.n = 0
        self.last = -1

    def update(self, i, x, y, phase=None):
        d = math.exp(-DECAY*(i-self.last)) if self.n else 0.0
        self.g *= d
        self.g += np.outer(x,x)
        self.b *= d
        self.b += np.outer(x,y)
        self.w = d*self.w+1
        self.bins *= d
        if phase is not None:
            self.bins[min(7,int(8*(phase%1)))] += 1
        self.n += 1
        self.last = i

    def predict(self, i, x, dim, bins=0):
        d = math.exp(-DECAY*(i-self.last))
        if self.n*DT < 0.60 or self.w*d*DT < 0.40:
            return None
        if bins and np.count_nonzero(self.bins*d*DT >= 0.025) < bins:
            return None
        reg = np.full(dim, max(1e-10,0.01*self.w))
        reg[0] = max(1e-10,1e-6*self.w)
        try:
            beta = np.linalg.solve(self.g[:dim,:dim]+np.diag(reg), self.b[:dim])
        except np.linalg.LinAlgError:
            return None
        out = x[:dim] @ beta
        return out if np.all(np.isfinite(out)) else None


class Fit:
    def __init__(self):
        self.ridge = Ridge(7,2)
        self.scores = {k:Score() for k in HYP_MODELS}
        self.last_seen = -1

    def forecasts(self, i, x, base):
        one = self.ridge.predict(i,x,3,4)
        three = self.ridge.predict(i,x,7,6)
        preds = {}
        if one is not None:
            preds["one"] = max(0.0,float(one[0]))
        if three is not None:
            preds["three"] = max(0.0,float(three[0]))
            preds["residual"] = max(0.0,base+float(three[1]))
        return preds

    def mature(self, i, x, phase, base, actual, preds):
        self.ridge.update(i,x,[actual, actual-base],phase)
        for k,p in preds.items():
            self.scores[k].update(i,p,base,actual)


def basis(phase, sigma=0.0, attenuate=False):
    x = [1.0]
    for k in (1,2,3):
        # Optional Gaussian moment attenuation, conditional on model covariance.
        weight = math.exp(-0.5*(TAU*k*sigma)**2) if attenuate else 1.0
        x.extend([weight*math.cos(TAU*k*phase),weight*math.sin(TAU*k*phase)])
    return np.array(x)


def scrambled_phase(i, uid):
    # Deterministic negative control; no future samples or global RNG state.
    z = (((i+1)*0x9e3779b1) ^ ((uid+1)*0x85ebca6b)) & 0xffffffff
    z = ((z ^ (z>>16))*0x7feb352d) & 0xffffffff
    z = ((z ^ (z>>15))*0x846ca68b) & 0xffffffff
    return (z ^ (z>>16))/4294967296


def evaluate(rows, tracks, horizon, scramble=False, attenuate=False, burn=15.0):
    """All issued predictions use only current/past inputs and matured scores."""
    evidence = np.array([row[2] for row in rows],dtype=float)
    y = evidence[:,0]
    en = evidence[:,2]
    running = np.r_[0.0,np.cumsum(y)]
    hist = Ridge(13)
    hs = {k:Score() for k in ("mean","persistence","ridge")}
    fits = {name:{} for name in tracks}
    pending = deque()
    names = ["basic","history"] + [f"{p}_{m}" for p in tracks for m in HYP_MODELS] + ["single_adaptive","pair_adaptive","combined"]
    sums = defaultdict(lambda: defaultdict(lambda: [0,0.0,0,0.0,0.0,Counter()]))
    records = []
    for i,row in enumerate(rows):
        # No targets mature until their timestamps arrive, including in training.
        while pending and pending[0][0] <= i:
            target,origin,hx,hpred,base,pred,selected,updates = pending.popleft()
            actual = float(y[target])
            hist.update(i,hx,[actual])
            for k,v in hpred.items():
                hs[k].update(i,v,base,actual)
            for fit,x,phase,ps in updates:
                fit.mature(i,x,phase,base,actual,ps)
            if rows[origin][0]/48000 >= burn:
                for key in ("all",section(rows[origin][0]/48000)):
                    for name,v in pred.items():
                        stat = sums[key][name]
                        stat[0] += 1
                        stat[1] += (v-actual)**2
                        if name in selected:
                            stat[2] += 1
                            stat[3] += (v-actual)**2
                            stat[4] += (base-actual)**2
                            stat[5][selected[name][2]] += 1
                records.append([rows[origin][0],actual,[pred[k] for k in names],selected])
        low = max(0,i+1-round(1.5/DT))
        mean = (running[i+1]-running[low])/(i+1-low)
        hx = np.array([1.,mean,*[y[max(0,i-l)] for l in (0,1,2,4,8,16,32)],
                       *[en[max(0,i-l)] for l in (0,2,8,16)]])
        hp = {"mean":float(mean),"persistence":float(y[i])}
        v = hist.predict(i,hx,len(hx))
        if v is not None:
            hp["ridge"] = max(0.0,float(v[0]))
        def choose(choices):
            ready = [k for k in choices if k in hp and hs[k].ready(i)]
            return hp[min(ready,key=lambda k:hs[k].err/hs[k].w)] if ready else hp["mean"]
        base = choose(("mean","persistence","ridge"))
        pred = {"basic":choose(("mean","persistence")),"history":base}
        selected, updates, all_options = {}, [], []
        for name,clock_rows in tracks.items():
            options = defaultdict(list)
            states = fits[name]
            for uid in list(states):
                if i-states[uid].last_seen > round(1.0/DT):
                    del states[uid]
            for c in clock_rows[i]:
                phase,sigma = c.project(horizon*DT)
                if sigma > 0.12:
                    continue
                if scramble:
                    phase = scrambled_phase(i,c.uid)
                fit = states.get(c.uid)
                if fit is None:
                    fit = states[c.uid] = Fit()
                fit.last_seen = i
                x = basis(phase,sigma,attenuate)
                ps = fit.forecasts(i,x,base)
                updates.append((fit,x,phase,ps))
                for k,p in ps.items():
                    ratio = fit.scores[k].ratio(i)
                    if ratio < 0.95:
                        option = (ratio,c.uid,k,p,c.support,c.rate,sigma,name)
                        options[k].append(option)
                        all_options.append(option)
            for k in HYP_MODELS:
                tag = f"{name}_{k}"
                pred[tag] = base
                if options[k]:
                    o = min(options[k],key=lambda v:(v[0],v[1]))
                    pred[tag] = o[3]
                    selected[tag] = [o[7],o[1],o[4],o[5],o[6],o[0]]
        for tag,pool in (("single_adaptive",[o for o in all_options if o[7]=="single"]),
                         ("pair_adaptive",[o for o in all_options if o[7]!="single"]),
                         ("combined",all_options)):
            pred[tag] = base
            if pool:
                o = min(pool,key=lambda v:(v[0],v[7],v[1],v[2]))
                pred[tag] = o[3]
                selected[tag] = [o[7],o[1],o[4],o[5],o[6],o[0],o[2]]
        # The last unscored origins are still issued; truncation cannot affect
        # previous predictions. No offline target or end time enters fitting.
        pending.append((i+horizon,i,hx,hp,base,pred,selected,updates))
    result = {}
    for key,methods in sums.items():
        result[key] = {}
        for name,(n,sse,used,us,bs,labels) in methods.items():
            result[key][name] = {"n":n,"rmse":math.sqrt(sse/n),"selected":used,
                                 "selected_fraction":used/n,
                                 "selected_rmse":math.sqrt(us/used) if used else None,
                                 "matched_history_rmse":math.sqrt(bs/used) if used else None,
                                 "selected_support":dict(labels)}
    return {"horizon_hops":horizon,"horizon_seconds":horizon*DT,"scramble":scramble,
            "attenuate":attenuate,"windows":result,"columns":names,"records":records}


def run(rows, horizons=(5,24), variants=("raw","scrambled","attenuated")):
    tracks = {"single":singles(rows)}
    summaries = {}
    for policy in POLICIES[1:]:
        tracks[policy],summaries[policy] = build_tracks(rows,policy)
    runs = []
    for horizon in horizons:
        for variant in variants:
            r = evaluate(rows,tracks,horizon,variant=="scrambled",variant=="attenuated")
            r["variant"] = variant
            runs.append(r)
    return summaries,runs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--records",type=Path,help="optional gzip forecast records")
    p.add_argument("--horizon",type=int,choices=(5,24),action="append")
    p.add_argument("--variant",choices=("raw","scrambled","attenuated"),action="append")
    args = p.parse_args()
    header,rows = load(args.trace)
    summaries,runs = run(rows,args.horizon or (5,24),args.variant or ("raw","scrambled","attenuated"))
    if args.records:
        with gzip.open(args.records,"wt") as f:
            json.dump(runs,f,separators=(",",":"),allow_nan=False)
    for r in runs:
        del r["records"]
    with open(args.trace,"rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    result = {"schema":"fullrate-clock-forecast/1","capture":header,"trace_sha256":digest,
              "ticks":len(rows),"trackers":summaries,"runs":runs}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
