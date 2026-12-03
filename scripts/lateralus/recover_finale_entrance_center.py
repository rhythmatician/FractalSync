"""Verify the finale entrance camera center against the original generator."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    generator_path,score_path,output_path=map(Path,sys.argv[1:4])
    generator_bytes,score_bytes=generator_path.read_bytes(),score_path.read_bytes()
    generator,score=json.loads(generator_bytes),json.loads(score_bytes)
    fps=score["fps"]
    if fps!=60 or generator["fps"]!=fps or len(generator["frames"])!=len(score["frames"]):
        raise ValueError("score clocks or lengths differ")
    first,end=round(437.5*fps),round(440.*fps)
    error=0.
    for i in range(first,end):
        for column in (2,3):
            error=max(error,abs(score["frames"][i][column]-generator["frames"][i][column]),abs(score["frames"][i][column]))
    if error!=0.:
        raise ValueError(f"finale entrance center is not exactly generator's zero: {error}")
    out={"version":1,"fps":fps,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
         "generator_sha256":hashlib.sha256(generator_bytes).hexdigest(),"first_frame":first,
         "end_frame_exclusive":end,"center":[0.,0.],"max_error":error,
         "source":"original generator; camera center is not modified by the finale zoom/rotation clock warp"}
    output_path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"frames":end-first,"max_error":error}))


if __name__=="__main__":main()
