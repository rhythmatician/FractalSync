"""Offline relationship-validity gate on canonical CycleBank v3 observations.

Competing Gaussian phase-contrast models, not a calibrated meter posterior.
Uses the same observations under lock, constant relative drift, and changing
relative drift. No onset target or future audio enters this gate.
"""
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from math import exp, gcd, hypot, isfinite, log, sqrt

import numpy as np

from persistent_common_clock import DT, TAU, eligible, section, wrap


@dataclass(frozen=True)
class Config:
    block_hops: int = 8
    window_seconds: float = 8.0
    min_seconds: float = 2.5
    min_turns: float = 2.0
    min_coverage: float = 0.8
    sigma_turns: float = 0.035
    correlation_seconds: float = 0.0
    rate_prior_hz: float = 0.12
    acceleration_prior_hz_s: float = 0.04
    min_log_evidence: float = 1.5
    relative_rate_tolerance: float = 0.005
    interval_z: float = 1.645
    max_relative_phase_rms_sigma: float = 2.0
    max_gap_seconds: float = 0.35
    max_unwrap_innovation: float = 0.22
    max_ratio_residual: float = 0.02
    max_candidates: int = 256
    require_equivalence: bool = True


@dataclass(frozen=True)
class ModePhase:
    segment: int
    tick: int
    turns: float
    rate: float


@dataclass(frozen=True)
class Evidence:
    status: str
    seconds: float
    samples: int
    common_rate: float
    log_evidence_lock_vs_drift: float | None = None
    slope_hz: float | None = None
    slope_sd_hz: float | None = None
    relative_slope: float | None = None
    relative_bound: float | None = None
    residual_rms: float | None = None
    log_evidence_linear: float | None = None
    log_evidence_quadratic: float | None = None


def whiten(t, values, correlation_seconds):
    """Stationary unit-variance OU covariance on irregular sample times."""
    values=np.array(values,dtype=float)
    if correlation_seconds<=0:
        return values
    rho=np.exp(-np.diff(t)/correlation_seconds)
    out=values.copy()
    out[1:]=(values[1:]-rho[:,None]*values[:-1])/np.sqrt(1-rho**2)[:,None]
    return out


class ContrastModel:
    """Integrated intercept cancels in marginal likelihood ratios.

    Let y=(q*phi_a-p*phi_b)/hypot(p,q) in unwrapped turns. Condition on
    sampling times and a fixed observation noise scale. H_lock: y=a+eps;
    H_drift: y=a+b*t+eps; H_accel: y=a+b*t+c*t^2/2+eps. b,c have independent
    zero-mean normal priors. Recenter t and regress out the common intercept.
    The log evidence formula is the Gaussian integral over the slopes.
    A finite rolling window is an explicit local-stationarity assumption.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.points = deque()
        self.last = None
        self.evidence = Evidence("warming", 0, 0, 0)
        self.prev_predict = None
        self.predictive_scores = Counter()

    def add(self, tick, y, common_rate, geometry):
        c = self.cfg
        if self.last is not None and tick-self.last < c.block_hops:
            return False
        self.last = tick
        # Score a truly forward forecast issued at the previous block. It is
        # a diagnostic, not a gate or a second use of the evidence likelihood.
        if self.prev_predict is not None:
            prev_tick, lock, linear, linear_rate = self.prev_predict
            dt = (tick-prev_tick)*DT
            if dt <= 2*c.block_hops*DT:
                self.predictive_scores["n"] += 1
                self.predictive_scores["lock_sse"] += (y-lock)**2
                self.predictive_scores["linear_sse"] += (y-linear-linear_rate*dt)**2
        self.points.append((tick,y,common_rate))
        while self.points and (tick-self.points[0][0])*DT > c.window_seconds:
            self.points.popleft()
        self.evidence = self.fit(geometry)
        return True

    def fit(self, geometry):
        c = self.cfg
        a = np.array(self.points,dtype=float)
        n = len(a)
        span = (a[-1,0]-a[0,0])*DT
        rate = float(a[:,2].mean())
        coverage = n / (span/(c.block_hops*DT)+1)
        if (span < c.min_seconds or span*rate < c.min_turns or n < 12 or coverage < c.min_coverage):
            self.prev_predict = None
            return Evidence("warming",span,n,rate)
        t = (a[:,0]-a[-1,0])*DT
        t_centered = t-t.mean()
        y = a[:,1]
        # Whiten all columns, including the common nuisance intercept, then
        # project out that intercept. For white noise this is just centering.
        design_raw = np.column_stack((t_centered,0.5*t_centered**2))
        w = whiten(t,np.column_stack((np.ones(n),y,design_raw)),c.correlation_seconds)
        intercept,w_y,w_x = w[:,0],w[:,1],w[:,2:]
        denom = intercept@intercept
        lock_mean = float(intercept@w_y/denom)
        x_mean = (intercept@w_x)/denom
        yc = w_y-intercept*lock_mean
        x = w_x-intercept[:,None]*x_mean
        inv_noise = 1/c.sigma_turns**2
        slope_prior = [c.rate_prior_hz,c.acceleration_prior_hz_s]
        log_ratios = []
        means = []
        sds = []
        for dim in (1,2):
            design = x[:,:dim]
            scale = np.array(slope_prior[:dim])
            # z = beta/scale, prior I. Posterior precision I + X'X/sigma².
            scaled = design*scale
            precision = np.eye(dim)+inv_noise*(scaled.T@scaled)
            score = inv_noise*(scaled.T@yc)
            posterior = np.linalg.solve(precision,score)
            # log p(y|alternative)-log p(y|lock). Shared intercept factors cancel.
            sign, logdet = np.linalg.slogdet(precision)
            assert sign > 0
            log_ratios.append(float((score@posterior-logdet)/2))
            means.append(posterior*scale)
            sds.append(float(scale[0]*sqrt(np.linalg.inv(precision)[0,0])))
        # Equal-weight mixture of the two independent-drift alternatives.
        evidence = float(log(2)-np.logaddexp(*log_ratios))
        slope = float(means[0][0])
        slope_sd = sds[0]
        relative = abs(slope)/(geometry*rate)
        # Practical equivalence, not a proof of equality. The linear model's
        # central normal interval must lie entirely inside the tolerance.
        bound = (abs(slope)+c.interval_z*slope_sd)/(geometry*rate)
        # Physical contrast scatter, not the whitened residual RMS.
        rms = float(sqrt(np.mean((y-lock_mean)**2)))
        self.prev_predict = (int(a[-1,0]),lock_mean,
                             float(lock_mean+(design_raw[-1,0]-x_mean[0])*slope),slope)
        if rms > c.max_relative_phase_rms_sigma*c.sigma_turns:
            status = "phase_scatter"
        elif evidence < -c.min_log_evidence:
            status = "drift_preferred"
        elif evidence < c.min_log_evidence:
            status = "inconclusive_model"
        elif c.require_equivalence and bound > c.relative_rate_tolerance:
            status = "inconclusive_equivalence"
        else:
            status = "lock_supported"
        return Evidence(status,span,n,rate,evidence,slope,slope_sd,relative,bound,rms,*log_ratios)


class Validator:
    def __init__(self,cfg=Config()):
        if (cfg.block_hops<1 or cfg.sigma_turns<=0 or cfg.correlation_seconds<0 or
            cfg.window_seconds<=cfg.min_seconds or cfg.rate_prior_hz<=0 or
            cfg.acceleration_prior_hz_s<=0 or cfg.relative_rate_tolerance<=0):
            raise ValueError("invalid model configuration")
        self.cfg=cfg
        self.epoch=None
        self.modes={}
        self.next_segment=0
        self.candidates={}
        self.counts=Counter()
        self.predictive_scores=Counter()
        self.max_active=0
        self.previous_tick=None

    def _unwrap(self,tick,m):
        uid,rate,phase=m[:3]
        current=phase/TAU
        prev=self.modes.get(uid)
        if prev is not None and (tick-prev.tick)*DT <= self.cfg.max_gap_seconds:
            dt=(tick-prev.tick)*DT
            predicted=prev.turns+0.5*(prev.rate+rate)*dt
            e=wrap(current-predicted)
            # Require an unambiguous local branch under the reported rate
            # forecast. No high-order generalized phase unwrapping.
            if abs(e)<=self.cfg.max_unwrap_innovation:
                return ModePhase(prev.segment,tick,predicted+e,rate)
            self.counts["unwrap_reset"]+=1
        self.next_segment+=1
        return ModePhase(self.next_segment,tick,current,rate)

    def step(self,row):
        sample,epoch,_,modes,relations=row
        tick=sample//1024
        if self.previous_tick is not None and tick != self.previous_tick+1:
            raise ValueError("expected uniform contiguous canonical hops")
        self.previous_tick=tick
        if epoch!=self.epoch:
            for model in self.candidates.values():
                self.predictive_scores.update(model.predictive_scores)
            self.modes.clear()
            self.candidates.clear()
            self.epoch=epoch
        direct={m[0]:self._unwrap(tick,m) for m in modes
                if eligible(m) and isfinite(m[2])}
        self.modes.update(direct)
        self.modes={uid:m for uid,m in self.modes.items()
                    if (tick-m.tick)*DT <= self.cfg.max_gap_seconds}
        # Candidate discovery is from actual native nominations, including
        # ambiguous/unstable ones; compare the models using their histories.
        # Model keys include segment IDs, not the short-lived tracker UID.
        # Missing a nomination does not erase evidence against a ratio.
        for a,b,m,n,res,_,_ in relations:
            if (a not in direct or b not in direct or a==b or m==n or
                not 1<=m<=8 or not 1<=n<=8 or gcd(m,n)!=1 or
                not isfinite(res) or res>self.cfg.max_ratio_residual):
                continue
            if a>b:
                a,b,m,n=b,a,n,m
            p,q=n,m
            rate=(direct[a].rate/p+direct[b].rate/q)/2
            if rate<0.15 or rate>6:
                continue
            key=(a,b,p,q,direct[a].segment,direct[b].segment)
            if key not in self.candidates:
                if len(self.candidates)>=self.cfg.max_candidates:
                    self.counts["capacity_rejected"]+=1
                    continue
                self.candidates[key]=ContrastModel(self.cfg)
                self.counts["created"]+=1
        statuses={}
        for key,model in list(self.candidates.items()):
            a,b,p,q,sa,sb=key
            ma,mb=self.modes.get(a),self.modes.get(b)
            if ma is None or mb is None or ma.segment!=sa or mb.segment!=sb:
                self.predictive_scores.update(model.predictive_scores)
                del self.candidates[key]
                self.counts["retired_segment"]+=1
                continue
            if a in direct and b in direct:
                norm=hypot(p,q)
                y=(q*ma.turns-p*mb.turns)/norm
                rate=(ma.rate/p+mb.rate/q)/2
                if model.add(tick,y,rate,p*q/norm):
                    self.counts["block_"+model.evidence.status]+=1
            # No new evidence is manufactured during a gap. Do not authorize
            # output if either constituent is missing, or a scored block is stale.
            if a in direct and b in direct and model.last is not None and tick-model.last < self.cfg.block_hops:
                statuses[key[:4]]=model.evidence
        by_pair=defaultdict(list)
        for key,e in statuses.items():
            if e.status=="lock_supported":
                by_pair[key[:2]].append(key)
        allowed={keys[0] for keys in by_pair.values() if len(keys)==1}
        self.counts["ambiguous_supported_ticks"]+=sum(len(v)>1 for v in by_pair.values())
        self.max_active=max(self.max_active,len(self.candidates))
        return allowed,statuses

    def summary(self):
        scores=self.predictive_scores.copy()
        for model in self.candidates.values():
            scores.update(model.predictive_scores)
        return {"config":asdict(self.cfg),"counts":dict(self.counts),"max_active":self.max_active,
                "forward_block_scores":dict(scores)}


def validate_tracks(rows,tracks,cfg=Config(),keep_evidence=False):
    """Gate original persistent estimates; do not change the phase estimator."""
    if len(rows)!=len(tracks):
        raise ValueError("track/row mismatch")
    val=Validator(cfg)
    windows=defaultdict(Counter)
    out=[]
    trace=[]
    for row,clocks in zip(rows,tracks):
        allowed,statuses=val.step(row)
        accepted=[c for c in clocks if c.key in allowed]
        out.append(accepted)
        for k in ("all",section(row[0]/48000)):
            w=windows[k]
            w["ticks"]+=1
            w["candidate_ticks"]+=bool(statuses)
            w["supported_ratio_ticks"]+=bool(allowed)
            w["original_ticks"]+=bool(clocks)
            w["gated_ticks"]+=bool(accepted)
            w["original_observations"]+=len(clocks)
            w["gated_observations"]+=len(accepted)
            w["supported_ratios"]+=len(allowed)
            for c in clocks:
                e=statuses.get(c.key)
                w["gate_"+(e.status if e else "missing_evidence")]+=1
        if keep_evidence:
            trace.append([row[0],[[list(k),asdict(e)] for k,e in sorted(statuses.items())],
                          [list(k) for k in sorted(allowed)],[c.uid for c in accepted]])
    return out,{**val.summary(),"windows":{k:dict(v) for k,v in windows.items()}},trace
