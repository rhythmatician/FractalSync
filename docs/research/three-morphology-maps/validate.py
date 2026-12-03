"""Checks for the offline three-map diagnostics."""
from pathlib import Path
import json
import numpy as np
from atlas import GL,FORMULA,BASE,cameras
from maps import VOLUME,instrument,HALF,topology,check_topology
from bottleneck import widest

HERE=Path(__file__).resolve().parent

def main():
    check_topology();rng=np.random.default_rng(283)
    for _ in range(50):
        d=rng.integers(0,8,(8,8,8)).astype(np.float64);b=widest(d)
        for tau in range(-1,8):assert np.count_nonzero(b>tau)==topology(d>tau)['span']
    gl=GL();checks=[]
    for i,id in enumerate('ABCD'):
        p=dict(BASE[id]);eyes,_,_=cameras(id,p);p.update(center=eyes[0],halfwidth=HALF[id],n=24)
        head='#version 330 core\n#define KIND '+str(i)+'\n';old=gl.compile(head+FORMULA+VOLUME.replace('logscale/max(count,1.),prefix,float(escaped)','0.,0.,0.'));new=gl.compile(head+instrument(FORMULA)+VOLUME)
        a=gl.draw(old,24*24,24,p)[:,:,0];b=gl.draw(new,24*24,24,p)[:,:,0];assert np.array_equal(a,b),(id,float(np.max(abs(a-b))))
        checks.append(dict(family=id,samples=int(a.size),exact_match=True))
    print(checks);(HERE/'evidence'/'validation.json').write_text(json.dumps(dict(renderer=gl.renderer,topology_fixtures=4,random_bottleneck_threshold_tests=450,field_parity=checks),indent=2)+'\n')
if __name__=='__main__':main()
