"""Deterministic clock-tracker controls; optionally replay native scalar evidence.

The known clock is used only for scoring, not for estimation or selection.
Run with the CycleBank v3 wheel for the additional native controls.
"""
import argparse
from collections import Counter, defaultdict, deque
import json
from math import cos, sin, sqrt, pi, gcd
from pathlib import Path

from persistent_common_clock import DT, TAU, Tracker, wrap, build_tracks
from check_fullrate_clock_forecasts import evaluate, singles, POLICIES


def mode(uid, rate, phase, i):
    return [uid, rate, TAU*wrap(phase), 0.9, 0, 0.0, 0.001, 1.0, 1.0, i+1]


def fixture(kind, seconds=16):
    rows, truth, rates = [], [], []
    theta = 0.0
    drift_b = 0.0
    history = deque(maxlen=32)
    for i in range(round(seconds/DT)):
        t = (i+1)*DT
        f = 0.8 + (0.12*sin(TAU*t/8) if kind == "drift" else 0.0)
        if kind == "step" and t >= 8:
            f = 1.0
        theta += f*DT
        fb = 4*f
        if kind == "near_ratio":
            fb *= 1.01
        if kind == "contradiction" and t >= 8:
            fb *= 1.20
        drift_b += (fb-4*f)*DT
        pa, pb = 3*theta+0.13, 4*theta-0.09+drift_b
        fa = 3*f
        if kind == "warp":
            pa += 0.12*sin(TAU*theta)
            pb += 0.08*sin(2*TAU*theta+0.4)
        a, b = mode(1,fa,pa,i), mode(2,fb,pb,i)
        if kind == "replacement" and t >= 8:
            b[0] = 3
        if kind == "ambiguous":
            a, b = mode(1,0.866*5.5,pa,i), mode(2,5.5,pb,i)
        modes = [a,b]
        if kind == "one_missing" and (3 <= t < 3.6 or 8 <= t < 8.6):
            modes = [a]
        if kind == "both_missing" and 4 <= t < 4.8:
            modes = []
        rel = []
        if kind == "ambiguous":
            for p,q in ((6,7),(7,8)):
                res = abs(q*a[1]-p*b[1])/abs(p*b[1])
                rel.append([1,2,q,p,res,0.0,0.0])
        elif len(modes) == 2:
            residual = abs(4*fa-3*fb)/abs(3*fb)
            if residual <= 0.02 and not (kind == "nomination_gap" and t%1.2 >= 0.95):
                ph = wrap(4*pa-3*pb)
                history.append(ph)
                variance = 1-sqrt(sum(cos(TAU*x) for x in history)**2+
                                  sum(sin(TAU*x) for x in history)**2)/len(history)
                rel = [[1,b[0],4,3,residual,TAU*ph,max(0.0,variance)]]
        if not rel:
            history.clear()
        y = 1+0.4*cos(TAU*theta)+0.25*cos(3*TAU*theta+0.5)
        energy = 0.8+0.1*cos(2*TAU*theta)
        epoch = int(kind == "epoch" and t >= 8)
        rows.append([(i+1)*1024,epoch,[y,y,energy],modes,rel])
        truth.append(theta)
        rates.append(f)
    return rows,truth,rates


def measure(rows, truth, rates, policy, native=False, coherent=True):
    tracker = Tracker(policy)
    tracks, gauge, errors = [], {}, defaultdict(list)
    available = Counter()
    phase_uncertainty = defaultdict(list)
    for i,row in enumerate(rows):
        cs = tracker.step(row)
        tracks.append(cs)
        for h in tracker.active.values():
            # Fix the gauge once at creation; never realign to later truth.
            gauge.setdefault(h.uid,wrap(h.phase-truth[i]))
        available["any_ticks"] += bool(cs)
        relevant = []
        for c in cs:
            if native and (c.key[2:] not in ((3,4),(4,3)) or abs(c.rate-rates[i]) > 0.10*rates[i]):
                continue
            relevant.append(c)
            if not coherent:
                continue
            errors["rate"].append(c.rate-rates[i])
            for k in (0,5,24):
                if i+k >= len(rows):
                    continue
                phase,sigma = c.project(k*DT)
                if sigma > 0.12:
                    continue
                error = wrap(phase-truth[i+k]-gauge[c.uid])
                errors[str(k)].append(error)
                phase_uncertainty[str(k)].append((abs(error)<=2*sigma,sigma))
        available["relevant_ticks"] += bool(relevant)
        available["relevant_observations"] += len(relevant)
    result = {**available,"ticks":len(rows),"longest_seconds":tracker.longest*DT,
              "counts":dict(tracker.counts)}
    for key,vals in errors.items():
        result[key+"_rmse"] = sqrt(sum(x*x for x in vals)/len(vals))
    for key,vals in phase_uncertainty.items():
        result[key+"_two_sigma_fraction"] = sum(x[0] for x in vals)/len(vals)
        result[key+"_mean_sigma"] = sum(x[1] for x in vals)/len(vals)
        result[key+"_n"] = len(vals)
    return tracks,result


def native_fixture(kind):
    import runtime_core as rc
    from capture_fullrate_cycle_clock import MODE_KEYS, RELATION_KEYS
    assert rc.CYCLE_BANK_VERSION == "cycle-bank/3"
    rows, truth, rates = fixture("drift" if kind == "drift" else "steady",24)
    bank = rc.CycleBank()
    out = []
    for i,(row,theta) in enumerate(zip(rows,truth)):
        a = 1+0.8*cos(TAU*3*theta+0.13)
        b = 1+0.8*cos(TAU*4*theta-0.09)
        if kind == "shape_change" and i*DT >= 10:
            a += 0.15*cos(TAU*6*theta+1.1)
            b += 0.15*cos(TAU*8*theta-0.7)
        bank.observe(row[0],DT,row[1],[("a",a),("b",b)])
        out.append([row[0],row[1],row[2],[[m[k] for k in MODE_KEYS] for m in bank.modes_as_dicts()],
                    [[r[k] for k in RELATION_KEYS] for r in bank.latest_relations()]])
    return out,truth,rates


def run(native=False):
    results = {}
    saved = {}
    for kind in ("steady","nomination_gap","one_missing","both_missing","drift","step",
                 "warp","near_ratio","contradiction","replacement","ambiguous","epoch"):
        rows,truth,rates = fixture(kind)
        r = {}
        for policy in POLICIES[1:]:
            tracks,res = measure(rows,truth,rates,policy,
                                 coherent=kind not in ("near_ratio","contradiction","ambiguous"))
            r[policy] = res
            saved[kind,policy] = (rows,tracks)
        results[kind] = r
    assert results["nomination_gap"]["persistent"]["any_ticks"] > results["nomination_gap"]["strict"]["any_ticks"]
    assert results["one_missing"]["anchor"]["any_ticks"] > results["one_missing"]["persistent"]["any_ticks"]
    for policy in POLICIES[1:]:
        assert not results["ambiguous"][policy].get("any_ticks",0)
        rows,tracks = saved["both_missing",policy]
        assert all(not cs for row,cs in zip(rows,tracks) if 4.36 <= row[0]/48000 < 4.8)
        rows,tracks = saved["contradiction",policy]
        assert all(not cs for row,cs in zip(rows,tracks) if row[0]/48000 >= 8.10)
        rows,tracks = saved["epoch",policy]
        before = {c.uid for row,cs in zip(rows,tracks) if row[1]==0 for c in cs}
        after = {c.uid for row,cs in zip(rows,tracks) if row[1]==1 for c in cs}
        assert before and after and not before.intersection(after)
    rows,tracks = saved["nomination_gap","persistent"]
    prefix = len(rows)//2
    assert build_tracks(rows[:prefix],"persistent")[0] == tracks[:prefix]
    full = evaluate(rows,{"single":singles(rows),"persistent":tracks},5,burn=0)
    short = evaluate(rows[:prefix],{"single":singles(rows[:prefix]),"persistent":tracks[:prefix]},5,burn=0)
    assert full["records"][:len(short["records"])] == short["records"]
    results["prefix_invariance"] = {"tracker_ticks":prefix,"forecast_records":len(short["records"]),"exact":True}
    if native:
        for kind in ("steady","drift","shape_change"):
            rows,truth,rates = native_fixture(kind)
            results["native_"+kind] = {p:measure(rows,truth,rates,p,native=True)[1] for p in POLICIES[1:]}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--native",action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.native),indent=2,allow_nan=False)+"\n")
