// Explicit 1080p historical-export handoff rendering. This produces new
// segments for review; it never overwrites the live score or frozen clip.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFile } from 'node:child_process';
import { createReadStream, constants as fsConstants } from 'node:fs';
import { copyFile, mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';

const root=resolve(dirname(fileURLToPath(import.meta.url)),'../..');
const [snapshotArg,clipArg,candidateArg,outputArg]=process.argv.slice(2);
if(!snapshotArg||!clipArg||!candidateArg||!outputArg||process.argv.length!==6)
  throw Error('usage: node render-validated-handoffs.mjs FULL_HD_SNAPSHOT CLIP CANDIDATE NEW_OUTPUT_DIR');
const snapshot=resolve(snapshotArg),clip=resolve(clipArg),candidatePath=resolve(candidateArg),output=resolve(outputArg);
try { await stat(output); throw Error('Output directory already exists'); }
catch(error) { if(error.code!=='ENOENT')throw error; }
const evidencePath=join(root,'docs/research/lateralus/offline-fullhd-join-nodes.json');
const rendererPath=join(root,'frontend/src/lib/juliaRenderer.ts');
const hash=x=>createHash('sha256').update(x).digest('hex');
const hashFile=async path=>{const digest=createHash('sha256');for await(const chunk of createReadStream(path))digest.update(chunk);return digest.digest('hex');};
const [evidenceBytes,rendererBytes,candidateBytes]=await Promise.all([readFile(evidencePath),readFile(rendererPath),readFile(candidatePath)]);
assert.equal(hash(evidenceBytes),'8353eaed9305d70a959156f52126b0489af3742cc4b65b00c9296db24b9a1849','Full-HD evidence changed');
assert.equal(hash(rendererBytes),'e5879501210b85a1eb71fb70c6eedf3d4c03da7170ff5b86b6af7545e1f28da7','Renderer source is not the tested version');
const evidence=JSON.parse(evidenceBytes),candidate=JSON.parse(candidateBytes);
const baseline=evidence.adjacent_paths.map(({side,times,knot_jets,interpolation})=>({side,times,knot_jets,interpolation}));
// Compare only canonical typed fields; ignore JSON property order and treat
// -0 and 0 equally because they do not change the rendered trajectory.
const sameArray=(a,b)=>Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&
  a.every((value,i)=>Array.isArray(value)?sameArray(value,b[i]):value===b[i]);
const samePath=(a,b)=>a?.side===b.side&&a?.interpolation===b.interpolation&&
  sameArray(a?.times,b.times)&&sameArray(a?.knot_jets,b.knot_jets);
const unchanged=Array.isArray(candidate.adjacent_paths)&&candidate.adjacent_paths.length===baseline.length&&
  candidate.adjacent_paths.every((path,i)=>samePath(path,baseline[i]))&&candidate.discrete_palette===evidence.discrete_palette.value;
assert.ok(!unchanged,'Unchanged candidate: reuse the original archived media instead of re-encoding it');
const parent=dirname(output),temp=await mkdtemp(join(parent,'.fractalsync-validated-join-'));
assert.ok(resolve(temp).startsWith(resolve(parent)+sep) && basename(temp).startsWith('.fractalsync-validated-join-'));
let server,browser;
try {
  const candidateCopy=join(temp,'candidate.json'),scorePath=join(temp,'prepared-score.json');
  await writeFile(candidateCopy,candidateBytes,{flag:'wx'});
  const run=promisify(execFile);
  await run(process.execPath,[join(root,'scripts/lateralus/prepare-matched-export.mjs'),snapshot,clip,scorePath,candidateCopy,'--full-hd'],{cwd:root,maxBuffer:1024*1024});
  const [score,pageBytes,shader]=await Promise.all([readFile(scorePath),readFile(join(snapshot,'rehearsal.html')),readFile(join(snapshot,'julia-rehearsal.frag'))]);
  assert.equal(hash(pageBytes),evidence.matched_export_page_sha256,'Matched page changed after validation');
  assert.equal(hash(shader),evidence.matched_export_shader_sha256,'Matched shader changed after validation');
  const pageHtml=pageBytes.toString('utf8');
  const html=pageHtml.replace('const t=audio.currentTime,k=','const t=window.exportTime??audio.currentTime,k=')
    .replace('window.rehearsalReady=true;',`window.drawExportFrame=(index)=>{window.exportTime=(index+.01)/score.fps;draw();};window.rehearsalReady=true;`);
  assert.ok(html.includes('window.drawExportFrame')&&html.includes('window.exportTime??'));
  const {createServer}=await import(pathToFileURL(join(root,'frontend/node_modules/vite/dist/node/index.js')));
  server=await createServer({root:join(root,'frontend'),configFile:false,appType:'custom',server:{host:'127.0.0.1',port:0,strictPort:true}});
  await server.listen();
  const address=server.httpServer.address(),base=`http://127.0.0.1:${address.port}`;
  browser=await chromium.launch({channel:'chrome',headless:true,args:['--ignore-gpu-blocklist','--enable-unsafe-swiftshader','--disable-background-timer-throttling']});
  assert.equal(browser.version(),'157.0.8103.80','Chrome version is not the verified environment');
  const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/rehearsal',route=>route.fulfill({body:html,contentType:'text/html'}));
  await page.route('**/__rehearsal.json',route=>route.fulfill({body:score,contentType:'application/json'}));
  await page.route('**/api/shader/julia.frag',route=>route.fulfill({body:shader,contentType:'text/plain'}));
  await page.route('**/__studio.mp3',route=>route.abort());
  await page.goto(`${base}/rehearsal`);
  await page.waitForFunction(()=>window.rehearsalReady);
  const gpu=await page.evaluate(()=>{const gl=document.querySelector('canvas').getContext('webgl');const info=gl.getExtension('WEBGL_debug_renderer_info');return info?gl.getParameter(info.UNMASKED_RENDERER_WEBGL):'';});
  assert.equal(gpu,'ANGLE (Intel, Intel(R) UHD Graphics 770 (0x0000A780) Direct3D11 vs_5_0 ps_5_0, D3D11)','GPU is not the verified environment');
  const render=async(start,end)=>page.evaluate(async ({start,end})=>{
    const canvas=document.querySelector('canvas');
    Object.assign(canvas.style,{position:'fixed',top:'0',left:'0',width:'1920px',height:'1080px',borderRadius:'0'});
    const encoded=[];let encodeError;
    const encoder=new VideoEncoder({output(chunk){const bytes=new Uint8Array(chunk.byteLength);chunk.copyTo(bytes);encoded.push(bytes.toBase64());},error(e){encodeError=e;}});
    const config={codec:'avc1.640028',width:1920,height:1080,framerate:30,bitrate:16000000,
      hardwareAcceleration:'prefer-hardware',latencyMode:'quality',avc:{format:'annexb'}};
    if(!(await VideoEncoder.isConfigSupported(config)).supported)throw Error('Verified H.264 configuration unavailable');
    encoder.configure(config);
    for(let frame=start;frame<end;frame++){
      if(encodeError)throw encodeError;
      window.drawExportFrame(frame*2);
      if(canvas.style.filter!=='none')throw Error('Unsupported CSS filter in handoff');
      const timestamp=Math.round(frame*1000000/30),duration=Math.round((frame+1)*1000000/30)-timestamp;
      const video=new VideoFrame(canvas,{timestamp,duration});
      encoder.encode(video,{keyFrame:frame===start||frame%60===0});video.close();
      if(encoder.encodeQueueSize>7)await new Promise(resolve=>encoder.addEventListener('dequeue',resolve,{once:true}));
    }
    await encoder.flush();if(encodeError)throw encodeError;encoder.close();return encoded;
  },{start,end});
  for(const [side,start,end] of [['pre',14378,14496],['post',15625,15691]]){
    const encoded=await render(start,end);assert.equal(encoded.length,end-start);
    await writeFile(join(temp,`${side}.h264`),Buffer.concat(encoded.map(x=>Buffer.from(x,'base64'))),{flag:'wx'});
  }
  assert.deepEqual(errors,[]);
  assert.equal(await hashFile(clip),evidence.full_hd_clip_sha256,'Clip changed after validation');
  const manifest={version:1,kind:'review_required_full_hd_handoff_segments',width:1920,height:1080,fps:30,
    pre:{file:'pre.h264',frames:118,first_song_frame:14378},post:{file:'post.h264',frames:66,first_song_frame:15625},
    candidate_sha256:hash(candidateBytes),prepared_score_sha256:hash(score),clip_sha256:evidence.full_hd_clip_sha256,
    source_score_sha256:evidence.matched_export_score_sha256,page_sha256:hash(pageBytes),shader_sha256:hash(shader),
    renderer_sha256:hash(rendererBytes),browser:browser.version(),gpu,
    limitations:'Newly encoded review segments only. Clip was not altered, audio/video not assembled, live score not modified. The restarted pre encoder is not guaranteed pixel-identical to the original full-length encoder; visual review is required.'};
  await writeFile(join(temp,'manifest.json'),JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
  await mkdir(output); // fails if any output directory already exists
  for(const name of ['pre.h264','post.h264','prepared-score.json','candidate.json','manifest.json'])
    await copyFile(join(temp,name),join(output,name),fsConstants.COPYFILE_EXCL);
  console.log(JSON.stringify({output,pre_frames:118,post_frames:66,clip_sha256:manifest.clip_sha256,note:manifest.limitations}));
} finally {
  if(browser)await browser.close();
  if(server)await server.close();
  await rm(temp,{recursive:true,force:true});
}
