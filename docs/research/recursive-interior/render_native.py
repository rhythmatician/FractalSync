"""Offline Linux Mesa EGL harness for the probe's own meshes, shaders and instances.
Not a benchmark of the browser or target laptop. OpenGL 3.3 desktop shader syntax
replaces the WebGL GLSL version and precision line; scene math is exported by Node.
"""
from pathlib import Path
import ctypes as c
import ctypes.util
import json, os, sys, subprocess, time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
W,H,N=(map(int,sys.argv[1:4]) if len(sys.argv)>3 else (640,360,8))
args=sys.argv[4:]
output_arg=next((a.split('=',1)[1] for a in args if a.startswith('--output=')),None)
OUT=Path(output_arg).resolve() if output_arg else ROOT/'frames'
resume='--resume' in args
options=[a for a in args if not a.startswith('--output=') and a!='--resume']
scene=json.loads(subprocess.check_output(['node',str(ROOT/'export.mjs'),str(W),str(H),str(N),*options]))
os.environ.setdefault('EGL_PLATFORM','surfaceless')
egl=c.CDLL(ctypes.util.find_library('EGL')); gl=c.CDLL(ctypes.util.find_library('GL'))
P=c.c_void_p; I=c.c_int; U=c.c_uint; F=c.c_float; S=c.c_char_p; B=c.c_ubyte; Z=c.c_ssize_t

def func(lib,name,restype,*args):
    f=lib[name];f.restype=restype;f.argtypes=args;return f

def ef(name,restype,*args):return func(egl,'egl'+name,restype,*args)
def gf(name,restype,*args):return func(gl,'gl'+name,restype,*args)
def attrs(*v):return (I*len(v))(*v)
display=ef('GetDisplay',P,P)(None);major=I();minor=I()
assert ef('Initialize',U,P,P,P)(display,c.byref(major),c.byref(minor)), 'EGL init'
assert ef('BindAPI',U,U)(0x30A2), 'OpenGL bind'
config=P();num=I();assert ef('ChooseConfig',U,P,P,P,I,P)(display,attrs(0x3033,1,0x3040,8,0x3024,8,0x3023,8,0x3022,8,0x3025,24,0x3038),c.byref(config),1,c.byref(num)) and num.value
surface=ef('CreatePbufferSurface',P,P,P,P)(display,config,attrs(0x3057,W,0x3056,H,0x3038));ctx=ef('CreateContext',P,P,P,P,P)(display,config,None,attrs(0x3098,3,0x30FB,3,0x30FD,1,0x3038));assert ctx and surface and ef('MakeCurrent',U,P,P,P,P)(display,surface,surface,ctx)
print('Renderer:',gf('GetString',S,U)(0x1F01).decode(),flush=True)

def shader(kind,source):
    obj=gf('CreateShader',U,U)(kind);src=source.replace('#version 300 es','#version 330 core').replace('precision highp float;','').encode();p=S(src);gf('ShaderSource',None,U,I,P,P)(obj,1,c.byref(p),None);gf('CompileShader',None,U)(obj);ok=I();gf('GetShaderiv',None,U,U,P)(obj,0x8B81,c.byref(ok))
    if not ok.value:
        buf=c.create_string_buffer(8192);gf('GetShaderInfoLog',None,U,I,P,P)(obj,8192,None,buf);raise RuntimeError(buf.value.decode())
    return obj
program=gf('CreateProgram',U)();attach=gf('AttachShader',None,U,U);attach(program,shader(0x8B31,scene['VS']));attach(program,shader(0x8B30,scene['FS']));gf('LinkProgram',None,U)(program);ok=I();gf('GetProgramiv',None,U,U,P)(program,0x8B82,c.byref(ok));assert ok.value,'link';gf('UseProgram',None,U)(program)
loc={n:gf('GetUniformLocation',I,U,S)(program,n.encode()) for n in ('vp','eye','scale','kind','portals[0]','entryCos','vault','twist','ratio')}

def data(a,dtype):return np.ascontiguousarray(a,dtype=dtype)
def ptr(a):return a.ctypes.data_as(P)
def gen(name):
    n=U();gf(name,None,I,P)(1,c.byref(n));return n.value
bindvao=gf('BindVertexArray',None,U);bind=gf('BindBuffer',None,U,U);buffer=gf('BufferData',None,U,Z,P,U);attrib=gf('VertexAttribPointer',None,U,I,U,B,I,P);enable=gf('EnableVertexAttribArray',None,U);divisor=gf('VertexAttribDivisor',None,U,U)
meshes=[]
for m in scene['meshes']:
    vao=gen('GenVertexArrays');bindvao(vao);vb=gen('GenBuffers');bind(0x8892,vb);v=data(m['v'],np.float32);buffer(0x8892,v.nbytes,ptr(v),0x88E4)
    for i in range(2):enable(i);attrib(i,3,0x1406,0,24,P(12*i))
    ib=gen('GenBuffers');bind(0x8893,ib);idx=data(m['i'],np.uint32);buffer(0x8893,idx.nbytes,ptr(idx),0x88E4)
    inst=gen('GenBuffers');bind(0x8892,inst)
    for i in range(4):enable(2+i);attrib(2+i,4 if i==3 else 3,0x1406,0,52,P(12*i));divisor(2+i,1)
    meshes.append((vao,inst,len(idx)))
gf('Viewport',None,I,I,I,I)(0,0,W,H);gf('Enable',None,U)(0x0B71);gf('Disable',None,U)(0x0B44);gf('ClearColor',None,F,F,F,F)(.014,.027,.037,1)
u1f=gf('Uniform1f',None,I,F);u1i=gf('Uniform1i',None,I,I);u3=gf('Uniform3fv',None,I,I,P);u4=gf('Uniform4fv',None,I,I,P);um=gf('UniformMatrix4fv',None,I,I,B,P);draw=gf('DrawElementsInstanced',None,U,I,U,P,I);finish=gf('Finish',None);read=gf('ReadPixels',None,I,I,I,I,U,U,P)
u1f(loc['entryCos'],scene['entryCos']);out=OUT;out.mkdir(parents=True,exist_ok=True);pixels=np.empty((H,W,4),np.uint8);timings=[];rows=[]
for i,f in enumerate(scene['frames']):
    if resume and (out/f'{i:04d}.png').exists():
        try:
            with Image.open(out/f'{i:04d}.png') as im:
                if im.size!=(W,H):raise ValueError('frame dimensions')
                im.verify()
        except (OSError, ValueError, SyntaxError):
            (out/f'{i:04d}.png').unlink()
        else:
            tri=sum(count//3*(len(items)//13) for (_,_,count),items in zip(meshes,f['instances']))
            rows.append(dict(t=f['t'],vault=f['vault'],lod=f['lod'],stage=f['stage'],scale=f['scale'],triangles=tri,visible=f['visible'],overlaps=f['overlaps'],capGap=f['capGap'],unrelatedMargin=f['unrelatedMargin'],shellMargin=f['shellMargin'],render_ms=None));continue
    start=time.perf_counter();gf('Clear',None,U)(0x4100);um(loc['vp'],1,0,ptr(data(f['vp'],np.float32)));u3(loc['eye'],1,ptr(data(f['eye'],np.float32)));u1f(loc['scale'],f['scale']);u1i(loc['vault'],int(f['vault']));u1f(loc['twist'],f['theta']*np.pi/180);u1f(loc['ratio'],f['r']);u4(loc['portals[0]'],4,ptr(data(f['portals'],np.float32)));tri=0
    for kind,((vao,inst,count),items) in enumerate(zip(meshes,f['instances'])):
        if not items:continue
        arr=data(items,np.float32);u1i(loc['kind'],kind);bindvao(vao);bind(0x8892,inst);buffer(0x8892,arr.nbytes,ptr(arr),0x88E8);n=len(arr)//13;draw(4,count,0x1405,None,n);tri+=count//3*n
    finish();elapsed=(time.perf_counter()-start)*1000;timings.append(elapsed);read(0,0,W,H,0x1908,0x1401,ptr(pixels));err=gf('GetError',U)();assert not err,hex(err);Image.fromarray(pixels[::-1,:,:3]).save(out/f'{i:04d}.png');rows.append(dict(t=f['t'],vault=f['vault'],lod=f['lod'],stage=f['stage'],scale=f['scale'],triangles=tri,visible=f['visible'],overlaps=f['overlaps'],capGap=f['capGap'],unrelatedMargin=f['unrelatedMargin'],shellMargin=f['shellMargin'],render_ms=elapsed))
    if i%max(1,N//10)==0:print(i,rows[-1],flush=True)
(out/'native_results.json').write_text(json.dumps(rows,indent=2));print('new-frame render ms p50/p95:',np.percentile(timings,[50,95]) if timings else 'all frames reused',flush=True)
