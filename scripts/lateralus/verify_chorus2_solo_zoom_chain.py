"""Replay Chorus 2 push, kick, handoff and following Solo/Post 2 zoom."""
import hashlib
import json
import math
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"


def smooth(x:float)->float:
    x=max(0.0,min(1.0,x))
    return x*x*x*(10.0+x*(-15.0+6.0*x))


def smooth7(x:float)->float:
    x=max(0.0,min(1.0,x))
    return x**4*(35.0+x*(-84.0+x*(70.0-20.0*x)))


def zoom(time:float,attack:float)->float:
    if time<246.98:
        age=time-231.02
        bar=9.0*.705881/2.0
        entrance=(1.0+.19*(1.0-smooth(age/.36)))**smooth(age/.7)
        kick=1.0+.24*attack*(1.0-smooth((age-bar)/.35))
        push=smooth(age/bar)*smooth((247.93-time)/.85)
        return 1.35*entrance*kick*(20.0/1.35)**push
    if time<249.38:
        return 20.0*(3.4/20.0)**smooth7((time-246.98)/2.4)
    if time<271.71:
        return 3.4
    return 3.4*(1.35/3.4)**smooth((time-271.71)/.7)


def main()->None:
    data=json.loads((DIR/"chorus2-solo-camera.json").read_bytes())
    post=json.loads((DIR/"pre2-post2-camera.json").read_bytes())
    score_raw=(DIR/"choreography-snapshot.json").read_bytes()
    if hashlib.sha256(score_raw).hexdigest()!=data["reference_sha256"] or data["reference_sha256"]!=post["reference_sha256"]:
        raise ValueError("score identity mismatch")
    score=json.loads(score_raw)
    fps=data["fps"]
    first=data["chorus"]["first_frame"]
    end=round((271.71+.7)*fps)
    attacks=data["chorus"]["kick_attack"]
    if fps!=60 or len(attacks)!=data["chorus"]["end_frame_exclusive"]-first:
        raise ValueError("kick source coverage mismatch")
    error=0.0
    for frame in range(first,end):
        attack=attacks[frame-first] if frame-first<len(attacks) else 0.0
        error=max(error,abs(zoom(frame/fps,attack)-score["frames"][frame][4]))
    if error>1e-11:
        raise ValueError(f"camera chain mismatch: {error}")
    print(f"Chorus 2 to Post 2 zoom: {end-first} frames, max error {error:.3g}")


if __name__=="__main__":
    main()
