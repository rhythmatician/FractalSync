// Real native project + Chromium + canonical Julia shader.
// Edited authored curves, prepared audio routing, exact-time preview,
// stale seek rejection, export parity and media EOF through the real UI.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';
import { startServer } from './serve.mjs';
import { fingerprint } from './project-files.mjs';

const directory=await mkdtemp(join(tmpdir(),'fractalsync-continuous-editor-'));
const {server,origin,workspace}=await startServer({directory,port:0});
let browser;
const near=(a,b)=>assert(Math.abs(a-b)<1e-10*Math.max(1,Math.abs(b)),String(a)+' != '+String(b));
try {
  await workspace.create({title:'Continuous project fixture',duration_seconds:1.25});
  const project=structuredClone(workspace.project);
  const envelope=(id,a,b)=>({kind:'envelope',interpolation:'septic',keys:[
    {id:id+'-start',time:0,value:a},{id:id+'-end',time:1.25,value:b},
  ]});
  for(const [id,a,b] of [
    ['camera.center_real',0,0.13],['camera.center_imag',0,-0.08],
    ['camera.rotation',0,0.65],['color.palette_phase',0,0.7],
    ['color.saturation',0.95,0.55],['color.brightness',0.3,0.55],
  ])project.routing.parameters.find(p=>p.id===id).authored=envelope(id,a,b);

  // Native-rate synthetic recording, deliberately shorter than the project.
  const rate=48000, count=rate*0.6, wav=Buffer.alloc(44+2*count);
  wav.write('RIFF');wav.writeUInt32LE(wav.length-8,4);wav.write('WAVEfmt ',8);
  wav.writeUInt32LE(16,16);wav.writeUInt16LE(1,20);wav.writeUInt16LE(1,22);
  wav.writeUInt32LE(rate,24);wav.writeUInt32LE(rate*2,28);
  wav.writeUInt16LE(2,32);wav.writeUInt16LE(16,34);wav.write('data',36);
  wav.writeUInt32LE(count*2,40);
  for(let i=0;i<count;i++)wav.writeInt16LE(Math.round(7000*Math.sin(2*Math.PI*120*i/rate)),44+2*i);
  const path=join(directory,'.tmp','fixture-upload.wav');await writeFile(path,wav);
  const {asset}=await workspace.addAsset({path,sha256:await fingerprint(path),byte_length:wav.length},'Short fixture.wav');
  project.assets.push(asset);
  project.routing.sources.push({id:'level',label:'Audio level',port:{kind:'control',
    semantic:'normalized_level',unit:'normalized_amplitude',bounds:{min:0,max:1}},
    clock:{kind:'song_seconds'},provenance:{kind:'unknown'}});
  project.source_bindings.push({source_id:'level',provider:{kind:'audio_rms',asset_id:asset.id,
    band:'low',low_hz:250,high_hz:2000,rms_window_seconds:0.045,normalization_gain:4}});
  const route=(id,parameter_id,value)=>({id,label:id,source_id:'level',parameter_id,
    depth:{parameter_id:id+'.depth',label:'Depth',unit:'unitless',bounds:{min:-0.1,max:0.1},
      authored:{kind:'constant',value}},bypassed:false});
  project.routing.routes.push(route('brightness-drive','color.brightness',0.08),
    route('scale-drive','julia.scale',-0.01));
  await workspace.update({project,revision:workspace.revision});
  await workspace.prepare(workspace.revision);

  browser=await chromium.launch({headless:true,...(process.env.PLAYWRIGHT_EXECUTABLE_PATH?
    {executablePath:process.env.PLAYWRIGHT_EXECUTABLE_PATH}:{}),args:['--enable-unsafe-swiftshader']});
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  page.setDefaultTimeout(60000);
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  // Observe actual shader inputs without replacing the renderer or evaluator.
  await page.addInitScript(()=>{
    const proto=WebGLRenderingContext.prototype, names=new WeakMap();
    const get=proto.getUniformLocation;
    proto.getUniformLocation=function(program,name){
      const location=get.call(this,program,name);
      if(location)names.set(location,name);
      return location;
    };
    window.nativePreviewUniforms={};
    for(const method of ['uniform1f','uniform2f','uniform4f']){
      const original=proto[method];
      proto[method]=function(location,...values){
        if(this.canvas.id==='preview'&&names.has(location))
          window.nativePreviewUniforms[names.get(location)]=values;
        return original.call(this,location,...values);
      };
    }
  });
  await page.goto(origin);
  const idle=()=>page.waitForFunction(()=>document.querySelector('#workspace').getAttribute('aria-busy')==='false');
  await idle();
  await page.waitForFunction(()=>document.querySelector('#preview').dataset.sampleTime==='0');
  const state=()=>page.evaluate(()=>fetch('/api/session').then(r=>r.json()));
  const edit=async action=>{
    const pending=page.waitForResponse(r=>r.url().endsWith('/api/update')&&r.request().method()==='POST');
    await action();
    const result=await pending;
    assert.equal(result.status(),200,await result.text());await idle();
    return state();
  };
  // Use actual editor controls to install a logarithmic zoom Bezier.
  await page.locator('#lane-list button').filter({hasText:'Camera zoom'}).click();
  await edit(()=>page.getByRole('button',{name:'Automate',exact:true}).click());
  const session=await edit(async()=>{
    const input=page.getByRole('spinbutton',{name:'Node 2 value',exact:true});
    await input.fill('2.25');await input.press('Tab');
  });
  assert.equal(session.project.routing.parameters.find(p=>p.id==='camera.zoom').authored.kind,'bezier');
  assert.equal(session.prepared,true,'A pure authored edit retains matching audio preparation');
  const revision=session.revision;

  async function seek(time){
    await page.evaluate(time=>{
      const input=document.querySelector('#time');
      input.value=String(time);input.dispatchEvent(new Event('change'));
    },time);
  }
  async function checkFrame(time){
    await seek(time);
    await page.waitForFunction(({time,revision})=>{
      const canvas=document.querySelector('#preview');
      return Number(canvas.dataset.sampleTime)===time&&Number(canvas.dataset.revision)===revision;
    },{time,revision});
    const frame=await workspace.transaction(()=>workspace.frame({revision,time_seconds:time}));
    const u=await page.evaluate(()=>window.nativePreviewUniforms);
    near(u.u_time[0],time);
    const p=frame.parameters;
    for(const [uniform,id] of [
      ['u_zoom','camera.zoom'],['u_viewRotation','camera.rotation'],
      ['u_hue','color.palette_phase'],['u_sat','color.saturation'],
      ['u_light1Params','color.brightness'],['u_light2Params','color.brightness'],
    ])near(u[uniform][0],p[id]);
    near(u.u_juliaSeed[0],p['julia.seed_real']);near(u.u_juliaSeed[1],p['julia.seed_imag']);
    near(u.u_viewCenter[0],p['camera.center_real']);near(u.u_viewCenter[1],p['camera.center_imag']);
    assert(frame.parameter_stacks['color.brightness'].resolved>frame.parameter_stacks['color.brightness'].authored);
    assert.notDeepEqual(frame.c_projection.authored,frame.c_projection.resolved);
    return frame;
  }
  const a=0.24213,b=0.24512;
  assert.equal(Math.floor(a*60),Math.floor(b*60));
  const first=await checkFrame(a),pixels=await page.locator('#preview').evaluate(c=>c.toDataURL());
  const second=await checkFrame(b);
  assert.notEqual(first.parameters['camera.zoom'],second.parameters['camera.zoom']);
  assert.notEqual(await page.locator('#preview').evaluate(c=>c.toDataURL()),pixels);

  // Hold the real Rust response for a superseded seek. A newer seek must
  // display its own exact sample; the obsolete response may never paint.
  let release,arrived;
  const blocked=new Promise(resolve=>{release=resolve;});
  const inFlight=new Promise(resolve=>{arrived=resolve;});
  const staleTime=0.312345,newTime=0.263579;
  await page.evaluate(()=>{
    window.previewTimes=[];
    const canvas=document.querySelector('#preview');
    new MutationObserver(()=>window.previewTimes.push(Number(canvas.dataset.sampleTime)))
      .observe(canvas,{attributes:true,attributeFilter:['data-sample-time']});
  });
  const handler=async route=>{
    if(route.request().postDataJSON()?.time_seconds!==staleTime)return route.continue();
    const response=await route.fetch();arrived();await blocked;await route.fulfill({response});
  };
  await page.route('**/api/frame',handler);
  try {
    await seek(staleTime);await inFlight;await seek(newTime);
    release();
    await page.waitForFunction(t=>Number(document.querySelector('#preview').dataset.sampleTime)===t,newTime);
    assert(!(await page.evaluate(()=>window.previewTimes)).includes(staleTime));
  } finally {release();await page.unroute('**/api/frame',handler);}

  const aligned=await checkFrame(0.25);
  const output=await workspace.transaction(()=>workspace.export('performance',{fps:4}));
  const saved=JSON.parse(await readFile(output,'utf8'));
  assert.deepEqual(saved.frames[1],aligned,'Preview/export evaluate the identical native project and source state');

  // Media remains clock authority at EOF instead of jumping to wall time.
  await page.locator('#play').click();
  await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('Monitored recording ended'));
  await page.waitForFunction(()=>{
    const audio=document.querySelector('#audio'),canvas=document.querySelector('#preview');
    return Math.abs(Number(canvas.dataset.sampleTime)-audio.duration)<1e-7;
  });
  const terminal=await page.evaluate(()=>({time:Number(document.querySelector('#preview').dataset.sampleTime),
    duration:document.querySelector('#audio').duration,paused:document.querySelector('#audio').paused}));
  near(terminal.time,terminal.duration);assert(terminal.paused);assert(terminal.time<1.25);
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({result:'passed',fractionalTimes:[a,b],exactShaderInputs:true,
    staleResponseDiscarded:true,exportParity:true,mediaEndpoint:terminal.time}));
}finally{
  await browser?.close();await new Promise(resolve=>server.close(resolve));
  await rm(directory,{recursive:true,force:true});
}
