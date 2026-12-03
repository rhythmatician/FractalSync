"""Research-only continuation on canonical CycleBank telemetry.

State: phase in turns and rate in Hz, with rate-random-walk covariance.
Uncertainty is conditional on the model, not a calibrated probability of meter.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import hypot, isfinite, pi, sqrt

DT = 1024 / 48000
TAU = 2 * pi


def wrap(x):
    return (x + 0.5) % 1 - 0.5


@lru_cache(None)
def bezout(p, q):
    return min((abs(u) + abs(v), u, v) for u in range(-8, 9)
               for v in range(-8, 9) if u*p + v*q == 1)[1:]


def eligible(m):
    return m[4] == 0 and m[3] >= 0.15 and 0.5 <= m[1] <= 6


def section(t):
    if t >= 390:
        return "390-end"
    if t >= 360:
        return "360-390"
    return f"{int(t // 60) * 60}-{(int(t // 60) + 1) * 60}"


@dataclass(frozen=True)
class Clock:
    uid: int
    key: tuple
    phase: float
    rate: float
    p00: float
    p01: float
    p11: float
    diffusion: float
    support: str
    age: float

    def project(self, seconds):
        var = self.p00 + 2*seconds*self.p01 + seconds**2*self.p11
        var += self.diffusion*seconds**3/3
        return ((self.phase + self.rate*seconds) % 1,
                sqrt(max(0.0, var) + 0.02**2))


class Hypothesis:
    def __init__(self, uid, key, a, b):
        self.uid, self.key = uid, key
        _, _, p, q = key
        u, v = bezout(p, q)
        self.phase = (u*a[2]/TAU + v*b[2]/TAU) % 1
        self.offset_a = wrap(a[2]/TAU - p*self.phase)
        self.offset_b = wrap(b[2]/TAU - q*self.phase)
        self.rate = (a[1]/p + b[1]/q)/2
        self.p00, self.p01, self.p11 = 0.06**2, 0.0, 0.15**2
        self.age = self.support_time = self.strict_time = self.turns = self.gap = 0.0
        self.joint_gap = 0.0
        self.hard = 0
        self.acquired = False

    @property
    def diffusion(self):
        return max(0.04, 0.12*self.rate)**2

    def advance(self):
        d, q = DT, self.diffusion
        self.phase = (self.phase + self.rate*d) % 1
        self.p00 += 2*d*self.p01 + d*d*self.p11 + q*d**3/3
        self.p01 += d*self.p11 + q*d*d/2
        self.p11 += q*d
        self.age += d
        self.gap += d
        self.joint_gap += d

    def update(self, delta, variance, index):
        # Scalar Kalman update using the pre-update covariance entries.
        a, b, c = self.p00, self.p01, self.p11
        x, y = (a, b) if index == 0 else (b, c)
        denom = (a if index == 0 else c) + variance
        self.phase = (self.phase + x*delta/denom) % 1
        self.rate += y*delta/denom
        self.p00 = max(1e-12, a - x*x/denom)
        self.p01 = b - x*y/denom
        self.p11 = max(1e-12, c - y*y/denom)

    def measurement(self, a, b):
        _, _, p, q = self.key
        fa, fb = a[1]/p, b[1]/q
        f = (fa+fb)/2
        ea = wrap(a[2]/TAU - p*self.phase - self.offset_a)
        eb = wrap(b[2]/TAU - q*self.phase - self.offset_b)
        ratio = abs(fa-fb)/max(f, 1e-12)
        # Wrapped generalized phase alone can alias. Also bound individual
        # phase innovations and their locally normalized disagreement.
        rel = abs(wrap(q*ea-p*eb))
        diff = abs(ea/p-eb/q)
        common_error = (p*ea+q*eb)/(p*p+q*q)
        rate_error = abs(f-self.rate)/max(f, 0.15)
        soft = (ratio <= 0.055 and rel <= 0.20 and diff <= 0.09 and
                max(abs(ea), abs(eb)) <= 0.25 and rate_error <= 0.16)
        hard = (ratio > 0.12 or rel > 0.40 or diff > 0.20 or
                max(abs(ea), abs(eb)) > 0.43 or rate_error > 0.35)
        return soft, hard, f, common_error, abs(fa-fb)

    def tick(self, a, b, native, policy):
        self.advance()
        observed = a is not None and b is not None
        soft, hard, f, e, fdiff = self.measurement(a,b) if observed else (False, False, 0, 0, 0)
        self.hard = self.hard + 1 if observed and hard else 0
        if self.hard >= 3:
            return None, "contradiction"
        if observed and soft and (native or policy in ("persistent", "anchor")):
            _, _, p, q = self.key
            multiplier = 1 if native else 4
            phase_var = max(0.012, 0.08/hypot(p,q))**2 * multiplier
            rate_var = max(0.015, 0.04*f, fdiff/2)**2 * multiplier
            self.update(e, phase_var, 0)
            self.update(f-self.rate, rate_var, 1)
            self.support_time += DT
            self.strict_time += DT if native else 0
            self.turns += self.rate*DT
            self.gap = self.joint_gap = 0.0
            label = "strict" if native else "soft"
        else:
            if policy == "strict":
                return None, "strict_dropout"
            label = "coast" if not hard else "contradicted"
            # One surviving constituent can refine phase and rate, but cannot
            # confirm the relationship. Do not count it toward acquisition.
            if policy == "anchor" and self.acquired and (a is None) != (b is None):
                _, _, p, q = self.key
                m, order, offset = (a,p,self.offset_a) if a is not None else (b,q,self.offset_b)
                e = wrap(m[2]/TAU-order*self.phase-offset)
                f = m[1]/order
                if (sqrt(self.p00+0.02**2)*order <= 0.25 and abs(e) <= 0.20 and
                        abs(f-self.rate)/max(f,0.15) <= 0.12 and self.joint_gap <= 0.75):
                    self.update(e/order, max(0.035,0.16/order)**2, 0)
                    self.update(f-self.rate, max(0.035,0.08*f)**2, 1)
                    self.gap = 0.0
                    label = "anchor"
            if self.gap > 0.35 or self.joint_gap > (0.75 if policy == "anchor" else 0.35):
                return None, "expired"
        if not 0.15 <= self.rate <= 6 or not isfinite(self.rate):
            return None, "rate_outside"
        self.acquired |= (self.support_time >= 0.35 and self.strict_time >= 0.18 and
                          self.turns >= 0.20)
        _, _, p, q = self.key
        uncertainty = sqrt(self.p00 + 0.02**2)
        if label in ("coast", "contradicted") and uncertainty*max(p,q) > 0.25:
            return None, "branch_uncertain"
        if not self.acquired or label == "contradicted" or uncertainty > 0.12:
            return False, label
        return Clock(self.uid, self.key, self.phase, self.rate, self.p00, self.p01,
                     self.p11, self.diffusion, label, self.age), label


class Tracker:
    def __init__(self, policy):
        if policy not in ("strict", "coast", "persistent", "anchor"):
            raise ValueError(policy)
        self.policy = policy
        self.active = {}
        self.next_uid = 0
        self.counts = Counter()
        self.epoch = None
        self.longest = 0
        self.runs = {}

    def step(self, row):
        _, epoch, _, modes, relations = row
        if epoch != self.epoch:
            self.active.clear()
            self.runs.clear()
            self.epoch = epoch
        observed = {m[0]: m for m in modes if eligible(m)}
        # Native m*fi=n*fj => orders p=n, q=m. Normalize ID ordering.
        nominated = defaultdict(list)
        for a,b,m,n,res,_,var in relations:
            if a not in observed or b not in observed or m == n or res > 0.02:
                continue
            if a > b:
                a,b,m,n = b,a,n,m
            if not 0.15 <= (observed[a][1]/n+observed[b][1]/m)/2 <= 6:
                continue
            nominated[a,b].append(((a,b,n,m), var))
        good = {entries[0][0] for entries in nominated.values()
                if len(entries) == 1 and entries[0][1] <= 0.15}
        self.counts["unique_strict_nominations"] += len(good)
        self.counts["ambiguous_pair_observations"] += sum(len(x)>1 for x in nominated.values())
        outputs = defaultdict(list)
        for key in sorted(set(self.active) | good):
            a,b,_,_ = key
            h = self.active.get(key)
            if h is None:
                if len(self.active) >= 64:
                    self.counts["capacity_rejected"] += 1
                    continue
                h = Hypothesis(self.next_uid, key, observed[a], observed[b])
                self.next_uid += 1
                self.active[key] = h
                self.counts["created"] += 1
                # Initialize at the current observation, not one hop ahead.
                h.phase = (h.phase - h.rate*DT) % 1
            aa, bb = observed.get(a), observed.get(b)
            if len(nominated.get((a,b), [])) > 1:
                aa = bb = None
            output, label = h.tick(aa,bb,key in good,self.policy)
            self.counts[label] += 1
            if output is None:
                del self.active[key]
            elif output is not False:
                outputs[a,b].append(output)
        result = []
        for candidates in outputs.values():
            if len(candidates) != 1:
                self.counts["ambiguous_acquired"] += len(candidates)
            else:
                result.extend(candidates)
        self.runs = {c.uid:self.runs.get(c.uid,0)+1 for c in result}
        self.longest = max(self.longest,max(self.runs.values(),default=0))
        self.counts["emitted"] += len(result)
        for c in result:
            self.counts["emitted_"+c.support] += 1
        return result


def build_tracks(rows, policy):
    tracker = Tracker(policy)
    tracks, windows = [], defaultdict(Counter)
    for row in rows:
        cs = tracker.step(row)
        tracks.append(cs)
        for k in ("all", section(row[0]/48000)):
            w = windows[k]
            w["ticks"] += 1
            w["available_ticks"] += bool(cs)
            w["clock_observations"] += len(cs)
            w["coast_observations"] += sum(c.support == "coast" for c in cs)
            w["anchor_observations"] += sum(c.support == "anchor" for c in cs)
            for horizon in (5,24):
                w[f"forecastable_{horizon}"] += any(c.project(horizon*DT)[1]<=0.12 for c in cs)
    return tracks, {"policy":policy,"counts":dict(tracker.counts),
                    "longest_run_seconds":tracker.longest*DT,
                    "windows":{k:dict(v) for k,v in windows.items()}}
