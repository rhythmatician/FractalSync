"""Render reproducible offline stills or movies with shared formula shaders.

Requires surfaceless EGL/OpenGL and ffmpeg for movies. No browser, live audio,
Player, training process or production Rust pipeline imports this experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from flights import PRESETS, sample_detail, sample_flight
from native import Renderer
from screen import diagnostics, shader_for, uniform_values

JITTERS = [(0.,0.), (-.25,-.25),(.25,.25),(-.25,.25),(.25,-.25)]


def render_frame(renderer: Renderer, values: dict, samples: int) -> np.ndarray:
    """Deterministic spatial AA only; no temporal accumulation or hidden state."""
    offsets = JITTERS[:1] if samples == 1 else JITTERS[1:3] if samples == 2 else JITTERS[1:]
    accum = np.zeros((renderer.height,renderer.width,3),dtype=np.float32)
    for offset in offsets:
        values['uJitter'] = offset
        frame = renderer.render(values).astype(np.float32)/255.
        # Approximate gamma-correct averaging of already tone-mapped samples.
        accum += frame**2.2
    return np.rint(np.clip((accum/len(offsets))**(1/2.2),0,1)*255).astype(np.uint8)


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('candidate',choices=list(PRESETS))
    ap.add_argument('--width',type=int,default=960)
    ap.add_argument('--height',type=int,default=540)
    ap.add_argument('--seconds',type=float,default=10.)
    ap.add_argument('--fps',type=int,default=30)
    ap.add_argument('--samples',type=int,choices=[1,2,4],default=2)
    ap.add_argument('--still',type=float,help='Normalized time for a single PNG')
    ap.add_argument('--detail',action='store_true',help='A only: fixed-morphology 64x physical camera approach')
    ap.add_argument('--specialize',action='store_true',help='B/C only: compile fixed schedule and identity rotation')
    ap.add_argument('--out',type=Path,default=Path(__file__).parent/'out')
    args=ap.parse_args()
    if args.seconds<=0 or args.fps<=0: ap.error('seconds and fps must be positive')
    if args.detail and args.candidate!='A': ap.error('--detail applies only to A')
    if args.specialize and args.candidate not in ('B','C'): ap.error('--specialize applies only to B/C')
    args.out.mkdir(parents=True,exist_ok=True)
    family=PRESETS[args.candidate]['family']
    source=shader_for(family)
    frozen={}
    if args.specialize:
        from specialization_probe import specialized_shader
        source,frozen=specialized_shader(args.candidate)
    source_hash=hashlib.sha256(source.encode()).hexdigest()
    prefix=args.candidate+('_detail' if args.detail else '')
    output=args.out/(prefix+('_still.png' if args.still is not None else '_flight.mp4'))
    frames=1 if args.still is not None else max(2,round(args.seconds*args.fps))
    timings=[];checks=[]
    encoder=None
    with Renderer(args.width,args.height,source) as renderer:
        initial=sample_detail(0.) if args.detail else sample_flight(args.candidate,0.)
        warm=uniform_values(initial,args.width,args.height)
        renderer.render(warm)  # Exclude shader JIT / first-target setup from frame timings.
        if args.still is None:
            encoder=subprocess.Popen([
                'ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo',
                '-pix_fmt','rgb24','-s',f'{args.width}x{args.height}',
                '-r',str(args.fps),'-i','-','-an','-c:v','libx264','-preset','medium',
                '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(output),
            ],stdin=subprocess.PIPE)
        try:
            for i in range(frames):
                t=args.still if args.still is not None else i/(frames-1)
                state=sample_detail(t) if args.detail else sample_flight(args.candidate,t)
                values=uniform_values(state,args.width,args.height)
                for key,expected in frozen.items():
                    if values[key]!=expected: raise ValueError('Flight changes specialized control '+key)
                start=time.perf_counter()
                frame=render_frame(renderer,values,args.samples)
                timings.append(time.perf_counter()-start)
                if encoder is None:
                    Image.fromarray(frame).save(output)
                else:
                    if encoder.stdin is None: raise RuntimeError('Missing ffmpeg input pipe')
                    encoder.stdin.write(frame.tobytes())
                if i in {0,frames//4,frames//2,3*frames//4,frames-1}:
                    values['uJitter']=[0.,0.];values['uMode']=1
                    checks.append({'frame':i,'t':t,**diagnostics(renderer.render_float(values))})
                    Image.fromarray(frame).save(args.out/f'{prefix}_key_{i:04d}.png')
                if i%30==0 or i==frames-1:
                    print(json.dumps({'candidate':args.candidate,'frame':i+1,'total':frames,
                                      'render_seconds':round(timings[-1],4)}),flush=True)
        finally:
            if encoder is not None:
                if encoder.stdin is not None: encoder.stdin.close()
                code=encoder.wait()
                if code: raise RuntimeError(f'ffmpeg exited {code}')
        report={
            'candidate':args.candidate,'detail_approach':args.detail,'width':args.width,'height':args.height,
            'frames':frames,'encoded_fps':args.fps if frames>1 else None,
            'samples_per_pixel':args.samples,'renderer':renderer.info,
            'specialized_constants':frozen,
            'shader_sha256':source_hash,'render_seconds_median':float(np.median(timings)),
            'render_seconds_p95':float(np.percentile(timings,95)),
            'render_seconds_total':float(sum(timings)),
            'timing_scope':'Warm software GL render, synchronous readback and spatial AA; excludes PNG/movie writing. Not target GPU throughput.',
            'keyframe_diagnostics':checks,
        }
        output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({'output':str(output),'report':report}),flush=True)


if __name__=='__main__': main()
