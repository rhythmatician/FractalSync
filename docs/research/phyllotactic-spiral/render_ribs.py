import math,numpy as np,vtk,tempfile
from matplotlib import font_manager
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
out=Path(__file__).resolve().parent / 'output'; out.mkdir(exist_ok=True)
a=.8;h=.6;tau=.24;q=.30;B=np.array([a,0,-h]);tilt=np.deg2rad(60)
Q=np.array([[np.cos(tilt),0,np.sin(tilt)],[0,1,0],[-np.sin(tilt),0,np.cos(tilt)]])
def rz(t):return np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1]])
def mesh(r,theta,depth=3,max_k=22,min_size=.012):
    verts=[];faces=[];colors=[];count=[0]*(depth+1)
    palette=np.array([[91,176,171],[107,193,174],[179,217,169],[242,208,130]],dtype=float)
    def tube(p0,p1,rings,n=10,col=(100,180,160)):
        u=p1-p0;u=u/np.linalg.norm(u);v=np.cross(u,[1,0,0] if abs(u[0])<.9 else [0,1,0]);v/=np.linalg.norm(v);w=np.cross(u,v)
        base=len(verts);ph=np.arange(n)*2*np.pi/n;circ=np.cos(ph)[:,None]*v+np.sin(ph)[:,None]*w
        for x,rad in rings:verts.extend(p0+x*(p1-p0)+rad*circ)
        for l in range(len(rings)-1):
            for j in range(n):
                i0=base+l*n+j;i1=base+l*n+(j+1)%n;i2=i1+n;i3=i0+n
                faces.extend([[i0,i1,i2],[i0,i2,i3]]);colors.extend([col,col])
    def rec(t,M,scale,d):
        count[d]+=1;col=palette[d];n=10 if d<2 else 6
        # Continuous logarithmic conical spiral, t in [0,K], joined to its limit at the origin.
        steps=min(180, max(20, int(12*max_k*abs(theta)/(2*np.pi)))) if d<2 else max(20,int(6*max_k*abs(theta)/(2*np.pi)))
        tt=np.linspace(0,max_k,steps+1);rr=r**tt;ph=theta*tt
        p=np.column_stack((a*rr*np.cos(ph),a*rr*np.sin(ph),-h*rr));p=np.concatenate((p,np.zeros((1,3))),axis=0)
        rad=np.concatenate((.052*rr,[.001]))
        tang=np.gradient(p,axis=0);tang/=np.linalg.norm(tang,axis=1)[:,None]
        v=np.cross(tang,[0,0,1]);bad=np.linalg.norm(v,axis=1)<1e-8;v[bad]=[1,0,0];v/=np.linalg.norm(v,axis=1)[:,None];w=np.cross(tang,v)
        ang=np.arange(n)*2*np.pi/n;circ=np.cos(ang)[None,:,None]*v[:,None,:]+np.sin(ang)[None,:,None]*w[:,None,:]
        vv=p[:,None,:]+rad[:,None,None]*circ;base=len(verts);verts.extend((vv.reshape(-1,3)@M.T+t))
        for l in range(len(p)-1):
            for j in range(n):
                i0=base+l*n+j;i1=base+l*n+(j+1)%n;i2=i1+n;i3=i0+n
                faces.extend([[i0,i1,i2],[i0,i2,i3]]);colors.extend([col,col])
        if d==depth:return
        for k in range(max_k):
            r_k=r**k;sz=scale*q*r_k
            if sz<min_size:break
            R=rz(k*theta);bp=r_k*R@B;center=t+M@bp
            rec(center,M@(q*r_k*R@Q),sz,d+1)
    rec(np.zeros(3),np.eye(3),1,0)
    return np.asarray(verts),np.asarray(faces,dtype=np.int64),np.asarray(colors,dtype=np.uint8),count

def render(r,angle,path):
    v,f,c,count=mesh(r,np.deg2rad(angle));print(r,angle,len(v),len(f),count,flush=True)
    points=vtk.vtkPoints();points.SetData(numpy_to_vtk(np.ascontiguousarray(v),deep=True));cells=vtk.vtkCellArray();cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*(len(f)+1),3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(f.ravel(),deep=True));pd=vtk.vtkPolyData();pd.SetPoints(points);pd.SetPolys(cells);cols=numpy_to_vtk(c,deep=True,array_type=vtk.VTK_UNSIGNED_CHAR);cols.SetName('color');pd.GetCellData().SetScalars(cols)
    norms=vtk.vtkPolyDataNormals();norms.SetInputData(pd);norms.ComputePointNormalsOn();norms.SplittingOff();norms.ConsistencyOn();norms.Update();mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(norms.GetOutputPort());mapper.SetScalarModeToUseCellData();mapper.SetColorModeToDirectScalars();actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetInterpolationToPhong();actor.GetProperty().SetAmbient(.22);actor.GetProperty().SetDiffuse(.8);actor.GetProperty().SetSpecular(.21);actor.GetProperty().SetSpecularPower(25)
    ren=vtk.vtkRenderer();ren.SetBackground(.044,.063,.086);ren.AddActor(actor)
    for loc,inten,col in [((2,-3,4),.85,(.92,1,1)),((-4,1,2),.46,(.60,.75,1)),((2,4,0),.5,(1,.72,.42))]:
        light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetPosition(*loc);light.SetFocalPoint(0,0,.45);light.SetIntensity(inten);light.SetColor(*col);ren.AddLight(light)
    camera=ren.GetActiveCamera();camera.SetPosition(2.1,-3.5,1.9);camera.SetFocalPoint(0,0,-.45);camera.SetViewUp(0,0,1);camera.ParallelProjectionOn();camera.SetParallelScale(1.04);ren.ResetCameraClippingRange()
    rw=vtk.vtkRenderWindow();rw.SetOffScreenRendering(1);rw.SetSize(680,670);rw.SetMultiSamples(8);rw.AddRenderer(ren);rw.Render();w=vtk.vtkWindowToImageFilter();w.SetInput(rw);w.Update();p=vtk.vtkPNGWriter();p.SetFileName(str(path));p.SetInputConnection(w.GetOutputPort());p.Write();rw.Finalize()

if __name__=='__main__':
    paths=[]
    for i,(r,ang) in enumerate([(.84,120),(.84,137.507764),(.91,137.507764)]):
        p=Path(tempfile.gettempdir())/f'spiral_{i}.png';render(r,ang,p);paths.append(p)
    canvas=Image.new('RGB',(2040,765),(11,16,22));draw=ImageDraw.Draw(canvas);font=font_manager.findfont('DejaVu Sans');ft=ImageFont.truetype(font,27);sm=ImageFont.truetype(font,20)
    for i,(p,title,sub) in enumerate(zip(paths,['r = 0.84, θ = 120°','r = 0.84, θ = golden angle','r = 0.91, θ = golden angle'],['Recursive spiral ribs, q = 0.30','Recursive spiral ribs, q = 0.30','Recursive spiral ribs, q = 0.30'])):
        canvas.paste(Image.open(p),(680*i,75));draw.text((680*i+28,18),title,font=ft,fill=(228,239,239));draw.text((680*i+28,48),sub,font=sm,fill=(152,176,188))
    canvas.save(out/'spiral_rib_experiment.png')
