"""Assemble the independently verified Chorus 2 and Human tracking weights."""
import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[2]
    doc=root/"docs/research/lateralus"
    chorus_path=doc/"chorus2-solo-camera.json"
    human_path=doc/"human-held-camera.json"
    release_path=doc/"human-solo-camera.json"
    score_path=doc/"choreography-snapshot.json"
    raw=[p.read_bytes() for p in (chorus_path,human_path,release_path,score_path)]
    chorus,human,release,score=map(json.loads,raw)
    ref=hashlib.sha256(raw[3]).hexdigest()
    if any(x["reference_sha256"]!=ref or x["fps"]!=score["fps"] for x in (chorus,human,release)):
        raise ValueError("tracking evidence belongs to a different score or clock")
    c=chorus["chorus"]
    handoff=chorus["handoff"]
    h=release["tracked_release"]
    out={"version":1,"fps":score["fps"],"reference_sha256":ref,
         "sources_sha256":[hashlib.sha256(x).hexdigest() for x in raw[:3]],
         "segments":[{"first_frame":c["first_frame"],"landmark":"fixed_point_minus","weights":c["tracking_weight"]},
                     {"first_frame":handoff["first_frame"],"landmark":"fixed_point_minus","weights":[1.-w for w in handoff["recenter_weight"]]},
                     {"first_frame":human["first_frame"],"landmark":"period_two_minus","weights":[1.]*len(human["seed_center"])},
                     {"first_frame":release["fill_first_frame"],"landmark":"period_two_minus","weights":[1.-w for w in h["release_weight"]]}]}
    target=doc/"poi-tracking-weights.json"
    target.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print([(s["first_frame"],len(s["weights"])) for s in out["segments"]])


if __name__=="__main__":main()
