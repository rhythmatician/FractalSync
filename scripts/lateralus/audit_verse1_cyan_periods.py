"""Sample period membership during annotated vocal interiors for cyan probes.

These intervals are candidate annotations, not exact transfer boundaries;
Newton failure is inconclusive and not a proof of non-membership.
"""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PHRASES=ROOT/"docs/research/lateralus/annotations/studio-rehearsal-phrases.json"

def attracting(c:complex,period:int)->bool:
    z=0j
    for _ in range(30):
        p=z;mult=1+0j
        for _ in range(period):mult*=2*p;p=p*p+c
        error=p-z
        if abs(error)<1e-13:
            if abs(mult)>=.995:return False
            p=z
            for _ in range(1,period):
                p=p*p+c
                if abs(p-z)<1e-9:return False
            return True
        if abs(mult-1)<1e-15:return False
        z-=error/(mult-1)
        if not (abs(z)<1e100):return False
    return False

def main()->None:
    phrases=json.loads(PHRASES.read_bytes())
    scores=[json.loads(Path(p).read_bytes())["frames"] for p in sys.argv[1:]]
    counts=[[0,0] for _ in scores];disagreements=0
    for row in phrases:
        if row["section"] not in ("verse_1","pre_chorus_1"):continue
        period=row["syllables"]
        start=int((row["start_seconds"]+.15)*60+.5)
        end=int((row["end_seconds"]-.15)*60+.5)
        for i in range(start,end,3):
            flags=[]
            for count,score in zip(counts,scores):
                count[1]+=1
                ok=attracting(complex(*score[i][:2]),period);flags.append(ok)
                if ok:count[0]+=1
            disagreements+=len(set(flags))>1
    print({"per_probe_success_and_total":counts,"classification_disagreements":disagreements})

if __name__=="__main__":main()
