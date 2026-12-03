"""Offline shader/preset screening, deliberately separate from FractalSync runtime."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from native import Renderer

HERE=Path(__file__).resolve().parent

def shader_for(family: str) -> str:
    path=HERE / (family+'.glsl')
    return (HERE/'scene.frag').read_text().replace('/* FORMULA */',path.read_text())

def uniform_values(preset: dict, width: int, height: int) -> dict:
    values={
        'uResolution':[float(width),float(height)], 'FOV':.5,
        'uMinEpsilon':1e-5,'uMaxDistance':30.,'uStepScale':.7,
        'uAOScale':.15,'uAOIntensity':2.3,'uExposure':1.,'uMaxSteps':384,'uMode':0,'uShadows':1,
        'uMaterial':0,'uJitter':[0.,0.],
    }
    values.update(preset.get('uniforms',preset))
    for key in ['Iterations','MI','MnIterations','ColorIterations','BoxIterations','SurfIterations','MengerIterations']:
        if key in values: values[key]=int(values[key])
    if not 1 <= values['uMaxSteps'] <= 1024: raise ValueError('uMaxSteps must be in 1..1024')
    if 'MinRad2' in values and not 0 < values['MinRad2'] <= 1: raise ValueError('MinRad2 must be in (0,1]')
    if 'Iterations' in values and not 1 <= values['Iterations'] <= 96: raise ValueError('Iterations must be in 1..96')
    if values.get('PK_MnScale',1.) <= 0: raise ValueError('PK_MnScale must be positive')
    for key in ['PK_MI','PK_MnIterations']:
        if key in values and not 0 <= values[key] <= 32: raise ValueError(key+' must be in 0..32')
    return {k:v for k,v in values.items() if isinstance(v,(float,int,list,tuple))}

def diagnostics(data: np.ndarray) -> dict:
    s=data[:,:,2]
    hit=s==1
    return {
        'hit_fraction':float(hit.mean()),'escape_fraction':float((s==2).mean()),
        'unresolved_fraction':float((s==0).mean()),'nonfinite_fraction':float((s<0).mean()),
        'steps_mean':float(data[:,:,1].mean()),'steps_p95':float(np.percentile(data[:,:,1],95)),
        'hit_distance_median':float(np.median(data[:,:,0][hit])) if hit.any() else None,
    }

def contact_sheet(paths: list[Path], labels: list[str], target: Path, columns: int=3) -> None:
    cells=[Image.open(p).convert('RGB') for p in paths]
    w,h=cells[0].size
    canvas=Image.new('RGB',(w*columns,(h+38)*((len(cells)+columns-1)//columns)),(14,19,25))
    draw=ImageDraw.Draw(canvas)
    try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    except OSError: font=ImageFont.load_default()
    for i,(cell,label) in enumerate(zip(cells,labels)):
        x=(i%columns)*w; y=(i//columns)*(h+38)
        canvas.paste(cell,(x,y));draw.text((x+10,y+h+10),label,fill=(220,226,231),font=font)
    canvas.save(target)

def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('presets',type=Path)
    ap.add_argument('--out',type=Path,default=HERE/'out')
    ap.add_argument('--width',type=int,default=480)
    ap.add_argument('--height',type=int,default=270)
    ap.add_argument('--select',default='')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    presets=json.loads(args.presets.read_text())
    paths=[];labels=[];results=[]
    renderers: dict[str,Renderer]={}
    try:
        for preset in presets:
            if args.select and args.select.lower() not in preset['name'].lower(): continue
            family=preset['family']
            if family not in renderers:
                renderers[family]=Renderer(args.width,args.height,shader_for(family))
            renderer=renderers[family]
            values=uniform_values(preset,args.width,args.height)
            start=time.perf_counter();frame=renderer.render(values);elapsed=time.perf_counter()-start
            stem=preset['name'].replace(' ','_').replace('/','_')
            path=args.out/(stem+'.png');Image.fromarray(frame).save(path)
            values['uMode']=1
            data=renderer.render_float(values)
            report={'name':preset['name'],'family':family,'beauty_seconds':elapsed,'renderer':renderer.info,**diagnostics(data)}
            results.append(report);paths.append(path);labels.append(preset['name'])
            print(json.dumps(report),flush=True)
        if paths: contact_sheet(paths,labels,args.out/'contact.png')
        (args.out/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
    finally:
        for renderer in renderers.values(): renderer.close()

if __name__=='__main__': main()
