// Offline research seam: evaluate only the geometry/shader/mesh portions of the
// self-contained browser probe. No browser or network dependency.
import {readFileSync} from 'node:fs';
const html=readFileSync(new URL('index.html',import.meta.url),'utf8');
function between(a,b){const i=html.indexOf(a),j=html.indexOf(b,i+1);if(i<0||j<0)throw Error('missing source section: '+a);return html.slice(i,j);}
const source=between('const TAU=','function shader(')+between('const blank=','function mesh(')+between('function visible(','let st=')+`
function frame(t,r,theta,W,H,rib=true,vault=true,lod=true,fractal=true,depth=4,detail=false){const w=world(r,theta*Math.PI/180),c=detail?closePath(w,t,theta*Math.PI/180,vault):path(w,t);const walls=w.nodes.filter(a=>visible(a.C,a.s*1.05,c,W/H)),tubes=w.tubes.filter(a=>visible(add(a.C,mul(a.M[2],a.sz[2]/2)),Math.hypot(a.sz[0],a.sz[2]/2),c,W/H)),rings=w.rings.filter(a=>visible(a.C,a.s*1.09,c,W/H));function pack(items){return items.flatMap(a=>[...a.M.flatMap((v,i)=>mul(v,a.s??a.sz[i])),...sub(a.C,c.C),a.d===DEPTH?1:a.id===''?2:0]);}return {t,r,theta,vault,lod,fractal,depth,detail,eye:[0,0,0],camera:c.C,visible:walls.length,scale:c.s,stage:c.i,vp:Array.from(mat(proj(W/H,Math.max(1e-8,c.s*.004),30),view([0,0,0],c.F,c.up))),portals:w.ex.flatMap(e=>[...e.M[2],e.cap]),instances:[fractal?[]:pack(walls),!fractal&&rib?pack(lod?walls.filter(a=>detailed(a,c,H)):walls):[],fractal?[]:pack(tubes),pack(rings),...(fractal?wallGroups(walls,c,H,depth,lod,detail).map(pack):Array.from({length:MAX_WALL_DEPTH+2},()=>[])),...(fractal?tubeGroups(tubes,c,H,depth,lod).map(pack):Array.from({length:TUBE_DEPTH+1},()=>[]))],unrelatedMargin:unrelatedMargin(w,c),shellMargin:shellMargin(w,c),...inspect(w)};}
return {VS,FS,meshes:[sphere(),ribs(),cylinder(),torus(),...Array.from({length:MAX_WALL_DEPTH+1},(_,d)=>vaultMesh(d)),vaultMesh(MAX_WALL_DEPTH,FOCUS_EXTRA),...Array.from({length:TUBE_DEPTH+1},(_,d)=>tubeVaultMesh(d))],entryCos:Math.cos(ENTRY),frames,frame,world,path,inspect,unrelatedMargin,shellMargin,len,dot};`;
const api=new Function('frames',source)([]);
if(process.argv.includes('--check')){
 let maxOverlap=0,minGap=Infinity,minMargin=Infinity,minShell=Infinity,maxJump=0,states=0;
 for(const r of [.70,.76,.82,.88,.94])for(const theta of [60,90,110,137.5,165,175]){const w=api.world(r,theta*Math.PI/180),d=api.inspect(w);maxOverlap=Math.max(maxOverlap,d.overlaps);minGap=Math.min(minGap,d.capGap);if(w.nodes.length!==85||w.tubes.length!==84)throw Error('tree counts');let prev=null;for(let i=0;i<=200;i++){const p=api.path(w,i/200);if(![...p.C,...p.F,...p.up,p.s].every(Number.isFinite)||Math.abs(api.len(p.F)-1)>1e-8||Math.abs(api.len(p.up)-1)>1e-8||Math.abs(api.dot(p.F,p.up))>1e-8)throw Error('bad path/frame');if(prev)maxJump=Math.max(maxJump,api.len(p.C.map((x,j)=>x-prev.C[j])));minMargin=Math.min(minMargin,api.unrelatedMargin(w,p));minShell=Math.min(minShell,api.shellMargin(w,p));prev=p;states++;}}
 if(maxOverlap!==0||minGap<=0||minShell<=0)throw Error('sampled geometry regression');
 // Compare the actual structural instance records, not bucket assignments.
 const packed=(f,lo,hi)=>f.instances.slice(lo,hi).flatMap(a=>Array.from({length:a.length/13},(_,i)=>a.slice(13*i,13*i+13).join(','))).sort();
 const count=f=>f.instances.reduce((n,a,i)=>n+a.length/13*api.meshes[i].i.length/3,0);
 let full=0,adaptive=0,peakFull=0,peakAdaptive=0,baseline=0;
 for(let i=0;i<24;i++){
   const t=i/23,r=.82+.065*Math.sin(2*Math.PI*t),theta=137.5+28*Math.sin(4*Math.PI*t);
   const a=api.frame(t,r,theta,960,540,true,true,false),b=api.frame(t,r,theta,960,540),old=api.frame(t,r,theta,960,540,true,true,true,false);
   for(const k of ['camera','vp','portals','scale','stage','shellMargin','unrelatedMargin'])if(JSON.stringify(a[k])!==JSON.stringify(b[k])||JSON.stringify(a[k])!==JSON.stringify(old[k]))throw Error('detail changed route/morphology '+k);
   for(const [lo,hi] of [[3,4],[4,10],[10,14]])if(JSON.stringify(packed(a,lo,hi))!==JSON.stringify(packed(b,lo,hi)))throw Error('LOD changed instance placement');
   if(JSON.stringify(packed(old,0,1))!==JSON.stringify(packed(b,4,10))||JSON.stringify(packed(old,2,3))!==JSON.stringify(packed(b,10,14)))throw Error('wall replacement changed structural instance placement');
   const na=count(a),nb=count(b);full+=na;adaptive+=nb;baseline+=count(old);peakFull=Math.max(peakFull,na);peakAdaptive=Math.max(peakAdaptive,nb);
 }
 if(adaptive>=full)throw Error('no detail reduction');
 const meshStats=[];
 for(let j=4;j<api.meshes.length;j++){
   const m=api.meshes[j],n=m.v.length/6,edge=new Map();let minRadius=Infinity,maxRadius=0,minArea2=Infinity;
   for(let i=0;i<n;i++){const [x,y,z]=m.v.slice(6*i,6*i+3),r=j<10?Math.hypot(x,y,z):Math.hypot(x,y);if(!Number.isFinite(r)||r<.819999||r>.980001||j>=10&&(z<0||z>1))throw Error('mesh bounds');minRadius=Math.min(minRadius,r);maxRadius=Math.max(maxRadius,r);}
   for(let i=0;i<m.i.length;i+=3){const [a,b,c]=m.i.slice(i,i+3);if(a<0||b<0||c<0||a>=n||b>=n||c>=n||a===b||b===c||a===c)throw Error('index');const p=m.v.slice(6*a,6*a+3),q=m.v.slice(6*b,6*b+3),r=m.v.slice(6*c,6*c+3),u=q.map((v,k)=>v-p[k]),v=r.map((v,k)=>v-p[k]),area=Math.hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]);if(!(area>0))throw Error('degenerate face at mesh '+j);minArea2=Math.min(minArea2,area);for(const [a1,b1] of [[a,b],[b,c],[c,a]]){const key=Math.min(a1,b1)*n+Math.max(a1,b1);edge.set(key,(edge.get(key)??0)+1);}}
   const counts=Array.from(edge.values()),boundaryEdges=counts.filter(c=>c===1).length,nonManifold=counts.filter(c=>c>2).length;
   const expected=j<9?60*4**(j-4):j===9?3*(20*4**4+8*3*4**3):180*4**(j-10)+40*2**(j-10);
   if(boundaryEdges!==expected||nonManifold!==0)throw Error('unexpected edge incidence at mesh '+j);
   meshStats.push({kind:j,vertices:n,triangles:m.i.length/3,minRadius,maxRadius,minArea2,boundaryEdges,expectedBoundaryEdges:expected,nonManifold});
 }
 const focus=api.frame(1,.82,137.5,960,540,true,true,true,true,4,true),start=api.frame(0,.82,137.5,960,540,true,true,true,true,4,true);
 if(![...focus.camera,...focus.vp,...start.camera].every(Number.isFinite)||!focus.instances[9].length)throw Error('focus route missing');
 console.log(JSON.stringify({states,maxOverlap,minGap,baselineMinMargin:minMargin,baselineMinShell:minShell,maxJump,matched:{frames:24,full,adaptive,peakFull,peakAdaptive,baseline,reduction:1-adaptive/full},focusScaleRatio:start.scale/focus.scale,meshStats},null,2));
}else{const W=Number(process.argv[2]??640),H=Number(process.argv[3]??360),N=Number(process.argv[4]??7),frames=[];for(let i=0;i<N;i++){const t=i/Math.max(1,N-1),detail=process.argv.includes('--detail'),r=detail?.82:.82+.065*Math.sin(2*Math.PI*t),theta=detail?137.5:137.5+28*Math.sin(4*Math.PI*t),arg=process.argv.find(a=>a.startsWith('--depth=')),depth=arg?Number(arg.split('=')[1]):4;if(!Number.isInteger(depth)||depth<0||depth>4)throw Error('invalid depth');frames.push(api.frame(t,r,theta,W,H,true,!process.argv.includes("--round"),!process.argv.includes("--full-detail"),!process.argv.includes('--baseline'),depth,detail));}console.log(JSON.stringify({VS:api.VS,FS:api.FS,meshes:api.meshes,entryCos:api.entryCos,W,H,frames}));}
