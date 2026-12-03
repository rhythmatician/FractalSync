"""Offline, finite-iteration visual atlas for FractalSync #347; see README.
Adapted formula mathematics from #347 (GPL-3.0-only); no clearance certification.
"""
import ctypes as C, os, json, time, argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
os.environ.setdefault('EGL_PLATFORM','surfaceless')
os.environ.setdefault('LP_NUM_THREADS','4')
HERE=Path(__file__).resolve().parent
I,U,P,F=C.c_int,C.c_uint,C.c_void_p,C.c_float
class GL:
    def __init__(self):
        e=C.CDLL('libEGL.so.1'); self.e=e
        def egl(n,r,*a):
            f=e[n];f.restype=r;f.argtypes=a;return f
        d=egl('eglGetDisplay',P,P)(None); x,y=I(),I()
        assert egl('eglInitialize',U,P,C.POINTER(I),C.POINTER(I))(d,C.byref(x),C.byref(y))
        assert egl('eglBindAPI',U,U)(0x30A2)
        attrs=(I*13)(0x3033,1,0x3040,8,0x3024,8,0x3023,8,0x3022,8,0x3021,8,0x3038);cfg=P();n=I()
        assert egl('eglChooseConfig',U,P,C.POINTER(I),C.POINTER(P),I,C.POINTER(I))(d,attrs,C.byref(cfg),1,C.byref(n)) and n.value
        s=egl('eglCreatePbufferSurface',P,P,P,C.POINTER(I))(d,cfg,(I*5)(0x3057,1,0x3056,1,0x3038))
        c=egl('eglCreateContext',P,P,P,P,C.POINTER(I))(d,cfg,None,(I*7)(0x3098,3,0x30FB,3,0x30FD,1,0x3038))
        assert s and c and egl('eglMakeCurrent',U,P,P,P,P)(d,s,s,c)
        get=egl('eglGetProcAddress',P,C.c_char_p)
        def g(n,r,*a):
            p=get(('gl'+n).encode());assert p,n;return C.CFUNCTYPE(r,*a)(p)
        defs={'GetString':(C.c_char_p,U),'CreateShader':(U,U),'ShaderSource':(None,U,I,C.POINTER(C.c_char_p),C.POINTER(I)),'CompileShader':(None,U),'GetShaderiv':(None,U,U,C.POINTER(I)),'GetShaderInfoLog':(None,U,I,C.POINTER(I),P),'CreateProgram':(U,), 'AttachShader':(None,U,U),'LinkProgram':(None,U),'GetProgramiv':(None,U,U,C.POINTER(I)),'GetProgramInfoLog':(None,U,I,C.POINTER(I),P),'UseProgram':(None,U),'DeleteShader':(None,U),'GenVertexArrays':(None,I,C.POINTER(U)),'BindVertexArray':(None,U),'GenFramebuffers':(None,I,C.POINTER(U)),'BindFramebuffer':(None,U,U),'GenTextures':(None,I,C.POINTER(U)),'BindTexture':(None,U,U),'TexImage2D':(None,U,I,I,I,I,I,U,U,P),'TexParameteri':(None,U,U,I),'FramebufferTexture2D':(None,U,U,U,U,I),'CheckFramebufferStatus':(U,U),'Viewport':(None,I,I,I,I),'GetUniformLocation':(I,U,C.c_char_p),'Uniform1i':(None,I,I),'Uniform1f':(None,I,F),'Uniform2f':(None,I,F,F),'Uniform3f':(None,I,F,F,F),'Uniform3fv':(None,I,I,C.POINTER(F)),'DrawArrays':(None,U,I,I),'ReadPixels':(None,I,I,I,I,U,U,P),'GetError':(U,),'Disable':(None,U)}
        self.g={n:g(n,*a) for n,a in defs.items()};f=self.g;self.renderer=f['GetString'](0x1F01).decode();print(self.renderer,flush=True)
        v,b,t=U(),U(),U();f['GenVertexArrays'](1,C.byref(v));f['BindVertexArray'](v.value);f['Disable'](0x0BD0);f['GenFramebuffers'](1,C.byref(b));f['GenTextures'](1,C.byref(t));self.tex=t.value;f['BindFramebuffer'](0x8D40,b.value);f['BindTexture'](0x0DE1,t.value);f['TexParameteri'](0x0DE1,0x2801,0x2600);f['TexParameteri'](0x0DE1,0x2800,0x2600);self.shape=None;self.locs={}
    def compile(self,src):
        f=self.g
        def sh(k,t):
            s=f['CreateShader'](k);data=t.encode();p=C.c_char_p(data);n=I(len(data));f['ShaderSource'](s,1,C.byref(p),C.byref(n));f['CompileShader'](s);ok=I();f['GetShaderiv'](s,0x8B81,C.byref(ok))
            if not ok.value:
                b=C.create_string_buffer(16384);f['GetShaderInfoLog'](s,len(b),None,b);raise RuntimeError(b.value.decode())
            return s
        v=sh(0x8B31,'#version 330 core\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(2.*p-1.,0.,1.);}')
        s=sh(0x8B30,src);p=f['CreateProgram']();f['AttachShader'](p,v);f['AttachShader'](p,s);f['LinkProgram'](p);ok=I();f['GetProgramiv'](p,0x8B82,C.byref(ok))
        if not ok.value:
            b=C.create_string_buffer(16384);f['GetProgramInfoLog'](p,len(b),None,b);raise RuntimeError(b.value.decode())
        f['DeleteShader'](v);f['DeleteShader'](s);return p
    def draw(self,p,w,h,u):
        f=self.g;f['UseProgram'](p)
        if self.shape!=(w,h):
            f['TexImage2D'](0x0DE1,0,0x8814,w,h,0,0x1908,0x1406,None);f['FramebufferTexture2D'](0x8D40,0x8CE0,0x0DE1,self.tex,0);assert f['CheckFramebufferStatus'](0x8D40)==0x8CD5;self.shape=(w,h)
        f['Viewport'](0,0,w,h)
        for k,v in u.items():
            if (p,k) not in self.locs:self.locs[p,k]=f['GetUniformLocation'](p,k.encode())
            l=self.locs[p,k]
            if l<0:continue
            if isinstance(v,(int,np.integer)):f['Uniform1i'](l,int(v))
            elif np.ndim(v)==0:f['Uniform1f'](l,float(v))
            elif np.ndim(v)==2:
                a=np.ascontiguousarray(v,dtype=np.float32);f['Uniform3fv'](l,len(a),a.ctypes.data_as(C.POINTER(F)))
            else:f[f'Uniform{len(v)}f'](l,*map(float,v))
        f['DrawArrays'](4,0,3);a=np.empty((h,w,4),np.float32);f['ReadPixels'](0,0,w,h,0x1908,0x1406,a.ctypes.data_as(P));assert f['GetError']()==0;return a[::-1].copy()
FORMULA='''
uniform int iters,repeats,innerI;
uniform float bscale,oscale,minr2,psize,poffset,mscale;
uniform vec3 csize,pc,offset,moffset,cs,rotation;
vec4 trap;
vec3 sorted(vec3 z){z=abs(z);if(z.x<z.y)z.xy=z.yx;if(z.x<z.z)z.xz=z.zx;if(z.y<z.z)z.yz=z.zy;return z;}
mat3 turn(vec3 d){vec3 a=radians(d),c=cos(a),s=sin(a);return mat3(c.z,s.z,0.,-s.z,c.z,0.,0.,0.,1.)*mat3(c.y,0.,-s.y,0.,1.,0.,s.y,0.,c.y)*mat3(1.,0.,0.,0.,c.x,s.x,0.,-s.x,c.x);}
float DE(vec3 p){trap=vec4(1e20);vec3 z=p;float der=1.;
#if KIND == 3
 float radius=max(abs(z.x),max(abs(z.y),abs(z.z)));
 for(int i=0;i<32;i++){if(i>=iters||radius>=60.)break;z=2.*clamp(z,-csize,csize)-z;float k=max(psize/max(dot(z,z),1e-30),1.);z*=k;der*=k;z+=pc;radius=max(abs(z.x),max(abs(z.y),abs(z.z)));if(i<4)trap=min(trap,abs(vec4(z,radius)));}
 z=sorted(z-offset);if(z.z<1./3.)z.z=2./3.-z.z;int n=0;
 for(int i=0;i<32;i++){if(n>=innerI||dot(z,z)>=100.)break;z=mscale*(z-moffset)+moffset;z=sorted(z);if(z.z<moffset.z/3.)z.z=2.*moffset.z/3.-z.z;n++;}
 return abs(.5*(z.x-moffset.x)*pow(mscale,-float(n))/der-poffset);
#else
 mat3 rot=turn(rotation);
 for(int i=0;i<96;i++){if(i>=iters)break;
#if KIND == 0
 z=2.*clamp(z,-1.,1.)-z;float rr=dot(z,z);if(i<4)trap=min(trap,vec4(abs(z),rr));float k=bscale/clamp(rr,minr2,1.);z=z*k+p;der=abs(k)*der+1.;if(rr>1000.)break;
#elif KIND == 1
 bool other=(i%(repeats+1)==repeats);if(other){z.xy=2.*clamp(z.xy,-1.,1.)-z.xy;float k=oscale/clamp(dot(z,z),minr2,1.);z=rot*(z*k+p.yxz);der=abs(k)*der+1.;}else{z=2.*clamp(z,-1.,1.)-z;float k=bscale/clamp(dot(z,z),minr2,1.);z=z*k+p;der=abs(k)*der+1.;}if(i<6)trap=min(trap,vec4(abs(z),dot(z,z)));if(dot(z,z)>1e6)break;
#else
 bool other=(i%(repeats+1)==repeats);if(other){z=rot*sorted(z);float h=.5*(oscale-1.)/oscale*cs.z;z.z=h-abs(z.z-h);z.xy=oscale*z.xy-(oscale-1.)*cs.xy;z.z*=oscale;der*=abs(oscale);}else{z=2.*clamp(z,-1.,1.)-z;float k=bscale/clamp(dot(z,z),minr2,1.);z=z*k+p;der=abs(k)*der+1.;}if(i<6)trap=min(trap,vec4(abs(z),dot(z,z)));if(dot(z,z)>1e6)break;
#endif
 }
#if KIND == 0
 return (length(z)-abs(bscale-1.))/der-pow(abs(bscale),float(1-iters));
#else
 return length(z)/max(der,1e-30);
#endif
#endif
}'''
SCENE='''
out vec4 frag;
uniform vec2 resolution;
uniform vec3 eye,forward,up,eyes[16],forwards[16],ups[16];
uniform int mode,steps;
uniform float fov,aoscale;
vec3 normalAt(vec3 p,float e){vec2 k=vec2(1.,-1.);vec3 g=k.xyy*DE(p+k.xyy*e)+k.yyx*DE(p+k.yyx*e)+k.yxy*DE(p+k.yxy*e)+k.xxx*DE(p+k.xxx*e);return normalize(g+vec3(1e-20));}
void main(){vec3 E=eye,F=forward,U=up;vec2 xy=gl_FragCoord.xy,res=resolution;
 if(mode==1){int tile=int(xy.x)/24;E=eyes[tile];F=forwards[tile];U=ups[tile];xy.x-=float(tile*24);res=vec2(24.,16.);}
 if(mode==2){int tile=int(xy.x);frag=vec4(DE(eyes[tile]),0.,0.,1.);return;}
 vec3 R=normalize(cross(F,U));U=normalize(cross(R,F));vec2 uv=(2.*xy-res)/res.y;vec3 rd=normalize(F+fov*(R*uv.x+U*uv.y));float t=0.,d=0.,e=0.;int status=0;
 for(int i=0;i<768;i++){if(i>=steps)break;e=max(1e-6,t*fov/res.y*.50);d=DE(E+t*rd);if(isnan(d)||isinf(d)){status=-1;break;}if(d<e){status=1;break;}t+=max(d*.65,e*.2);if(t>30.){status=2;break;}}
 if(mode==1||mode==3){frag=vec4(t,float(status),d,1.);return;}
 vec3 sky=vec3(.035,.060,.083);vec3 color=sky;
 if(status==1&&t>0.){vec3 p=E+t*rd;vec4 a=trap;vec3 n=normalAt(p,max(e*.7,2e-7));if(dot(n,rd)>0.)n=-n;
 float ao=0.,w=1.,sw=0.;for(int i=0;i<5;i++){float h=max(e*5.,aoscale*.025)*pow(2.,float(i));ao+=w*clamp(1.-DE(p+n*h)/h,0.,1.);sw+=w;w*=.75;}ao=clamp(1.-2.1*ao/sw,.10,1.);
 vec3 key=normalize(-F*.65+U*.65-R*.7);vec3 fill=normalize(-F*.4-U*.25+R*.8);float diff=max(dot(n,key),0.),fi=max(dot(n,fill),0.),head=max(dot(n,-rd),0.);
 float m=clamp(.5+.22*sin(2.7*log(1.+abs(a.w)))+.22*sin(4.*a.y),0.,1.);vec3 albedo=mix(vec3(.24,.40,.43),vec3(.66,.45,.23),m);
 float spec=pow(max(dot(n,normalize(key-rd)),0.),36.);color=albedo*(vec3(.08,.12,.17)*ao+vec3(1.25,1.10,.93)*diff*sqrt(ao)+vec3(.25,.46,.60)*fi*ao+vec3(.12)*head*ao)+vec3(.25,.21,.16)*spec*ao;
 color=mix(color,sky,(1.-exp(-t/22.))*.65);
 }else if(status==0)color=sky*.25;else if(status<0)color=vec3(1.,0.,1.);
 color=pow(clamp((color*(2.51*color+.03))/(color*(2.43*color+.59)+.14),0.,1.),vec3(1./2.2));frag=vec4(color,1.);
}'''
def unit(v):
    v=np.array(v,float);return v/np.linalg.norm(v)
BASE={
'A':dict(eye=[-1.16945,-1.12305,-2.79412],target=[6.16354,-1.00522,-2.00173],up=[-.619851,-.17831,.764193],fov=.62536,iters=18,bscale=2.39128,minr2=.25,aoscale=.5),
'B':dict(eye=[-1.3185628249,-1.1254460164,-2.8102328696],target=[-.3244773257,-1.1094725738,-2.7028137392],up=[-.619851,-.17831,.764193],fov=.6,iters=24,bscale=2.39128,oscale=1.5,minr2=.25,repeats=1,cs=[1.,1.,1.],rotation=[0.,0.,0.],aoscale=.08),
'C':dict(eye=[.6,.4,.2],target=[-.32998110995,.74874291623,.31624763874],up=[0.,0.,1.],fov=.6,iters=32,bscale=2.,oscale=3.,minr2=.25,repeats=2,cs=[1.,1.,1.],rotation=[0.,0.,0.],aoscale=.08),
'D':dict(eye=[3.31065,3.10625,1.5466],target=[3.30933,3.08269,1.55097],up=[-.0673774,.00207852,-.00917631],fov=.4,iters=11,innerI=5,psize=1.06348,csize=[1.0084,1.,1.0084],pc=[1.97016,-.03052,-.1194],poffset=.00262,offset=[.55552,.48148,-.1852],mscale=3.,moffset=[1.4898,1.95918,1.10202],aoscale=.3)}
SLICES=[
('C','C_scale','Box + Menger3 | stage scales','bscale','Box scale',[1.35,1.6,1.8,2.,2.25,2.6,3.],'oscale','Menger scale',[1.7,2.1,2.6,3.,3.4,3.9,4.5]),
('D','D_grid','Pseudo-Kleinian/Menger | inversion and translation','pc.0','Julia constant X',[1.35,1.55,1.75,1.97016,2.15,2.35,2.6],'psize','Inversion size',[.45,.65,.85,1.06348,1.3,1.6,2.]),
('C','C_fold','Box + Menger3 | rotated fold','rotation.2','Menger rotation Z (deg)',[-42.,-25.,-12.,0.,12.,25.,42.],'cs.2','Menger Z offset',[.35,.55,.8,1.,1.25,1.6,2.]),
('D','D_julia','Pseudo-Kleinian/Menger | transverse Julia slice','pc.1','Julia constant Y',[-.7,-.4,-.2,-.03052,.15,.35,.65],'pc.2','Julia constant Z',[-.8,-.5,-.3,-.1194,.1,.35,.65]),
('D','D_shape','Pseudo-Kleinian/Menger | inner geometry','moffset.0','Menger offset X',[.65,.95,1.2,1.4898,1.8,2.15,2.5],'moffset.2','Menger offset Z',[.4,.65,.85,1.10202,1.35,1.65,2.]),
('A','A_positive','Mandelbox | positive scale','bscale','Box scale',[1.55,1.85,2.12,2.39128,2.65,3.,3.35],'minr2','Minimum radius squared',[.045,.1,.18,.25,.38,.55,.78]),
('A','A_negative','Mandelbox | negative scale','bscale','Box scale',[-3.4,-2.9,-2.4,-2.,-1.7,-1.4,-1.15],'minr2','Minimum radius squared',[.045,.1,.18,.25,.38,.55,.78]),
('B','B_scale','Box + Surf | stage scales','bscale','Box scale',[1.6,1.85,2.1,2.39128,2.65,2.9,3.2],'oscale','Surf scale',[1.05,1.2,1.35,1.5,1.7,1.95,2.25])]
def change(p,k,v):
    if '.' in k:
        k,i=k.split('.');p[k]=list(p[k]);p[k][int(i)]=v
    else:p[k]=v
def cameras(id,p):
    e=np.array(p['eye']);f=unit(np.array(p.pop('target'))-e);u=unit(p['up']);r=unit(np.cross(f,u));u=unit(np.cross(r,f));p.update(eye=e,forward=f,up=u)
    s={'A':.85,'B':.85,'C':.45,'D':.85}[id]
    a=[(e,f,u),(e,unit(f+r*.9),u),(e,unit(f-r*.9),u),(e,unit(f+u*.8),u)]
    for de,df in [(f*.4,f),(f*.9,f),(f*1.7,f),(-f*.75,f),(r*.6,f),(-r*.6,f),(u*.6,f),(-u*.6,f),(r+f,unit(-r+f)),(-r+f,unit(r+f)),(u+f,unit(f-u)),(-u+f,unit(f+u))]:a.append((e+s*de,df,u))
    return tuple(np.array([v[k] for v in a]) for k in range(3))
def score(a,d):
    t,s=a[:,:,0],a[:,:,1];h=float((s==1).mean());bad=float((s<=0).mean());good=(s==1)&(t>1e-5)
    if not np.isfinite(d) or d<=2e-5 or not good.any():return -100.,dict(hit=h,unresolved=bad,median=None)
    p10,med,p90=np.quantile(t[good],[.1,.5,.9]);spread=np.log1p(p90/max(p10,1e-5));v=1.9*h-.8*bad+.4*min(spread,3.)-.45*max(0.,np.log(.012/max(p10,1e-8)))-.18*max(0.,np.log(med/8.));return float(v),dict(hit=h,unresolved=bad,median=float(med),p10=float(p10),p90=float(p90))
def font(n):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)
def sheet(rows,title,xname,xs,yname,ys,path,w,h,adaptive):
    left,top,gap=112,104,5;im=Image.new('RGB',(left+len(xs)*(w+gap)+gap,top+len(ys)*(h+25+gap)+34),(16,22,29));dr=ImageDraw.Draw(im)
    dr.text((16,10),title,font=font(25),fill=(235,241,244));dr.text((16,46),'Adaptive local camera (pose ID; not registered views)' if adaptive else 'Fixed camera (not a global morphology or navigability classification)',font=font(15),fill=(173,192,200));dr.text((left,67),xname,font=font(13),fill=(190,205,212));dr.text((8,68),yname[:18],font=font(11),fill=(190,205,212))
    for i,x in enumerate(xs):dr.text((left+i*(w+gap)+w/2,94),f'{x:.5g}',anchor='ms',font=font(15),fill=(228,236,239))
    for j,y in enumerate(ys):
        yy=top+j*(h+25+gap);dr.text((left-8,yy+h/2),f'{y:.5g}',anchor='rm',font=font(14),fill=(228,236,239))
        for i,c in enumerate(rows[j]):
            xx=left+i*(w+gap);im.paste(c['ad' if adaptive else 'fixed'],(xx,yy));k=c['pose'] if adaptive else 0;m=c['metrics'][k];txt=f"P{k:02d}  hit {100*m['hit']:.0f}%"+('  unresolved' if m['unresolved']>.02 else '')
            if c['centers'][k]<=2e-5:txt='near numerical surface'
            dr.text((xx+3,yy+h+3),txt,font=font(11),fill=(230,181,113) if c['centers'][k]<=2e-5 else (163,184,193))
            if i==3 and j==3 and 'negative' not in path.stem:dr.rectangle((xx,yy,xx+w-1,yy+h-1),outline=(247,204,101),width=3)
    dr.text((16,im.height-23),'Gold: #347 reference morphology. Finite iterations. Hit fractions measured at 24×16; blank views do not rule out other routes.',font=font(12),fill=(166,183,191));im.save(path,quality=94)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--only',nargs='*');ap.add_argument('--width',type=int,default=192);ap.add_argument('--height',type=int,default=120);args=ap.parse_args();w,h=args.width,args.height
    gl=GL();progs={};measure=HERE/'measurements.json';res=json.loads(measure.read_text()) if measure.exists() else {'renderer':gl.renderer,'slices':{}}
    for id,name,title,xk,xn,xs,yk,yn,ys in SLICES:
        if args.only and name not in args.only:continue
        start=time.monotonic();p0=dict(BASE[id]);eyes,fs,ups=cameras(id,p0)
        if id not in progs:progs[id]=gl.compile('#version 330 core\n#define KIND '+str('ABCD'.index(id))+'\n'+FORMULA+SCENE)
        prog=progs[id];rows=[]
        for y in ys:
            row=[]
            for x in xs:
                p=dict(p0);change(p,xk,x);change(p,yk,y);p.update(eyes=eyes,forwards=fs,ups=ups,resolution=[w,h],mode=2,steps=300);centers=gl.draw(prog,16,1,p)[0,:,0].astype(float)
                p['mode']=1;raw=gl.draw(prog,16*24,16,p);scores,metrics=zip(*(score(raw[:,i*24:(i+1)*24],centers[i]) for i in range(16)));best=int(np.argmax(scores));p.update(mode=0,steps=520)
                def image():return Image.fromarray(np.uint8(np.nan_to_num(gl.draw(prog,w,h,p)[:,:,:3]).clip(0,1)*255+.5))
                fixed=image();p.update(eye=eyes[best],forward=fs[best],up=ups[best]);ad=image() if best else fixed.copy()
                row.append(dict(x=x,y=y,pose=best,centers=centers.tolist(),scores=list(scores),metrics=list(metrics),ad=ad,fixed=fixed))
            rows.append(row)
        for adaptive in (False,True):sheet(rows,title,xn,xs,yn,ys,HERE/f'{name}_{"adaptive" if adaptive else "fixed"}.jpg',w,h,adaptive)
        res['slices'][name]=dict(id=id,xkey=xk,ykey=yk,xs=xs,ys=ys,eyes=eyes.tolist(),forwards=fs.tolist(),ups=ups.tolist(),cells=[[{k:v for k,v in c.items() if k not in ('fixed','ad')} for c in row] for row in rows],seconds=time.monotonic()-start)
        measure.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print(name,'done',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
