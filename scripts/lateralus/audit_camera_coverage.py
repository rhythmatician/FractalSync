"""Audit frame-index coverage of hash-bound camera evidence; never fill gaps.

Usage: python scripts/lateralus/audit_camera_coverage.py [output.json]
The result distinguishes reconstructed operations from recorded camera values.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/"docs/research/lateralus"


def main():
    score_bytes=(DOC/"choreography-snapshot.json").read_bytes()
    score=json.loads(score_bytes)
    ref=hashlib.sha256(score_bytes).hexdigest()
    fps=score["fps"]
    count=len(score["frames"])
    if fps!=60:
        raise ValueError("audit only defines the verified studio 60 Hz clock")
    channels={name:[None]*count for name in ("center","zoom","rotation")}
    def read(name):
        data=json.loads((DOC/name).read_bytes())
        if data["reference_sha256"]!=ref or data["fps"]!=fps:
            raise ValueError(f"wrong reference or clock: {name}")
        return data
    def cover(name,first,end,kind,artifact):
        if first<0 or first>end or end>count:
            raise ValueError(f"invalid frame range {artifact}: {first}:{end}")
        for i in range(first,end):
            # Existing coverage takes priority; this preserves a single concise
            # classification while leaving redundant overlaps out of the map.
            if channels[name][i] is None:
                channels[name][i]={"kind":kind,"artifact":artifact}
    a=read("opening-camera-components.json")
    for row in a["frames"]:
        i=row["frame"]
        if abs(row["final_zoom"]-score["frames"][i][4])>1e-12:
            raise ValueError(f"opening zoom mismatch at {i}")
        for ch in channels: cover(ch,i,i+1,"operation", "opening-camera-components.json")
    a=read("chorus1-camera-components.json")
    first=a["first_frame"]
    for k,row in enumerate(a["camera"]):
        if max(abs(row[j]-score["frames"][first+k][ix]) for j,ix in enumerate((2,3,4,9)))>1e-12:
            raise ValueError("chorus 1 camera mismatch")
    for ch in channels: cover(ch,first,a["end_frame_exclusive"],"hybrid", "chorus1-camera-components.json")
    a=read("pre2-post2-camera.json")
    for key in ("prechorus2","postchorus2"):
        v=a[key]
        for ch in channels: cover(ch,v["first_frame"],v["end_frame_exclusive"],"operation" if key=="prechorus2" or ch!="rotation" else "hybrid", "pre2-post2-camera.json")
    a=read("chorus2-solo-camera.json")
    for key in ("chorus","handoff","solo"):
        v=a[key]
        for ch in channels: cover(ch,v["first_frame"],v["end_frame_exclusive"],"recorded_state" if key in ("handoff","solo") and ch=="rotation" else ("derived_tracking" if ch=="center" and key!="solo" else "operation"), "chorus2-solo-camera.json")
    a=read("bridge-zoom-baseline.json")
    if len(a["final_zoom"])!=a["end_frame_exclusive"]-a["first_frame"]:
        raise ValueError("bridge baseline frame range differs")
    for k,value in enumerate(a["final_zoom"]):
        if abs(value-score["frames"][a["first_frame"]+k][4])>1e-12:
            raise ValueError("bridge baseline zoom mismatch")
    cover("zoom",a["first_frame"],a["end_frame_exclusive"],"hybrid","bridge-zoom-baseline.json")
    a=read("swing-camera-target.json")
    cover("center",a["bridge_first_frame"],a["end_frame_exclusive"],"operation","swing-camera-target.json")
    cover("rotation",a["bridge_first_frame"],a["end_frame_exclusive"],"hybrid","swing-camera-target.json")
    a=read("bridge-swing-camera.json")
    f=a["center_rotation_first_frame"]
    for ch in ("center","rotation"): cover(ch,f,f+len(a["center_rotation"]),"generator_output", "bridge-swing-camera.json")
    f=a["bridge_first_frame"]; cover("zoom",f,f+len(a["bridge_frames"]),"hybrid", "bridge-swing-camera.json")
    f=a["gap_first_frame"]; cover("zoom",f,f+len(a["gap_recorded_zoom"]),"recorded", "bridge-swing-camera.json")
    cover("zoom",a["swing_spline_first_frame"],a["swing_spline_end_exclusive"],"operation", "swing-zoom-spline.json")
    f=a["swing_generator_first_frame"]; cover("zoom",f,f+len(a["swing_generator_zoom"]),"generator_output", "bridge-swing-camera.json")
    a=read("human-held-camera.json");f=a["first_frame"];e=f+len(a["seed_center"])
    for ch in channels: cover(ch,f,e,"derived_tracking" if ch=="center" else "operation", "human-held-camera.json")
    a=read("human-solo-camera.json");f=a["fill_first_frame"];e=f+len(a["fill_camera"])
    for ch in channels: cover(ch,f,e,"hybrid", "human-solo-camera.json")
    f=a["solo_intro_first_frame"];e=f+len(a["solo_intro_camera"])
    for ch in channels: cover(ch,f,e,"generator_output", "human-solo-camera.json")
    v=a["solo_hold"];f=round(v["start"]*fps);e=round(v["end"]*fps)
    for ch in channels: cover(ch,f,e,"operation" if ch!="rotation" else "recorded_state", "human-solo-camera.json")
    a=read("finale-camera-warp.json");f=round(a["start_seconds"]*fps);e=round(a["end_seconds"]*fps)+1
    for ch in ("zoom","rotation"):cover(ch,f,e,"hybrid", "finale-camera-warp.json")
    a=read("finale-entrance-center.json")
    for i in range(a["first_frame"],a["end_frame_exclusive"]):
        if score["frames"][i][2:4]!=a["center"]:
            raise ValueError("finale entrance center mismatch")
    cover("center",a["first_frame"],a["end_frame_exclusive"],"generator_output", "finale-entrance-center.json")
    a=read("finale-camera-drives.json");f=a["first_frame"];e=a["end_frame_exclusive"]
    for ch in channels:cover(ch,f,e,"hybrid" if ch in ("zoom","rotation") else "operation", "finale-camera-drives.json")
    a=read("live-spiral-inputs.json")
    # Verify the coupled reconstruction; values are not substituted from the
    # reference just because the stored interval looks plausible.
    subprocess.run([sys.executable,str(ROOT/"scripts/lateralus/verify_live_spiral_inputs.py"),str(DOC/"live-spiral-inputs.json"),str(DOC/"choreography-snapshot.json")],check=True,stdout=subprocess.DEVNULL)
    f=a["first_frame"];e=f+len(a["base_frames"])
    for ch in channels:cover(ch,f,e,"derived_tracking", "live-spiral-inputs.json")
    a=read("pinch-camera.json");f=a["first_frame"];e=a["end_frame_exclusive"]
    for ch in channels:cover(ch,f,e,"hybrid", "pinch-camera.json")
    a=read("outro-camera-components.json")
    f=a["zoom_first_frame"];cover("zoom",f,f+len(a["zoom_frames"]),"operation", "outro-camera-components.json")
    f=a["rotation_first_frame"];e=f+len(a["rotation"])
    cover("rotation",f,e,"recorded_state", "outro-camera-components.json")
    cover("center",a["center_first_frame"],e,"operation", "outro-camera-components.json")
    result={"version":1,"reference_sha256":ref,"fps":fps,"frame_count":count,"channels":{}}
    for name,values in channels.items():
        runs=[]
        first=0
        for i in range(1,len(values)+1):
            if i==len(values) or values[i]!=values[first]:
                runs.append({"first_frame":first,"end_frame_exclusive":i,"evidence":values[first]})
                first=i
        missing=sum(v is None for v in values)
        result["channels"][name]={"uncovered_frames":missing,"runs":runs}
    result["classification_notes"]={"operation":"verified operation, possibly using a pinned studio feature", "hybrid":"verified operation plus recorded inputs or state", "derived_tracking":"verified coupled trajectory; not independent free camera controls", "recorded":"opaque retained frames", "recorded_state":"stateful result or initial state retained", "generator_output":"verified generator samples, not decomposed into controls"}
    output=Path(sys.argv[1]) if len(sys.argv)>1 else DOC/"camera-evidence-coverage.json"
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v["uncovered_frames"] for k,v in result["channels"].items()}))


if __name__=="__main__":main()
