// Encode a diagnostic copy of the historical pre-handoff using the current
// Vite renderer, without touching the score, snapshot, clip, or live page.
import assert from 'node:assert/strict';
import { open, readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';

const [snapshot,output,side='pre',base='http://127.0.0.1:3192',variant='matched-joins'] = process.argv.slice(2);
if(!snapshot||!output||!['pre','post'].includes(side)||!['matched-joins','full-hd'].includes(variant)) throw Error('usage: node render-matched-pre-diagnostic.mjs SNAPSHOT OUTPUT_H264 [pre|post] [SERVER] [matched-joins|full-hd]');
const [width,height]=variant==='full-hd'?[1920,1080]:[960,540];
// The full-HD original exporter flushed after 120 frames; preserve its first
// batch length when comparing the first 66 post-handoff frames.
const [start,end]=side==='pre'?[variant==='full-hd'?14400:14378,14496]:[15625,variant==='full-hd'?15745:15691];
const [score,pageHtml,shader,evidence]=await Promise.all([
  readFile(`${snapshot}/rehearsal.json`),readFile(`${snapshot}/rehearsal.html`,'utf8'),
  readFile(`${snapshot}/julia-rehearsal.frag`),
  readFile(new URL(`../../docs/research/lateralus/${variant==='full-hd'?'offline-fullhd-join-nodes.json':'offline-join-nodes.json'}`,import.meta.url)).then(x=>JSON.parse(x)),
]);
const hash=x=>createHash('sha256').update(x).digest('hex');
assert.equal(hash(score),evidence.matched_export_score_sha256);
assert.equal(hash(Buffer.from(pageHtml)),evidence.matched_export_page_sha256);
assert.equal(hash(shader),evidence.matched_export_shader_sha256);
const html=pageHtml.replace('const t=audio.currentTime,k=','const t=window.exportTime??audio.currentTime,k=')
  .replace('window.rehearsalReady=true;',`window.drawExportFrame=(index)=>{window.exportTime=(index+.01)/score.fps;draw();};window.rehearsalReady=true;`);
assert.ok(html.includes('window.drawExportFrame')&&html.includes('window.exportTime??'));
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--ignore-gpu-blocklist','--enable-unsafe-swiftshader','--disable-background-timer-throttling']});
try {
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/rehearsal',route=>route.fulfill({body:html,contentType:'text/html'}));
  await page.route('**/__rehearsal.json',route=>route.fulfill({body:score,contentType:'application/json'}));
  await page.route('**/api/shader/julia.frag',route=>route.fulfill({body:shader,contentType:'text/plain'}));
  await page.route('**/__studio.mp3',route=>route.abort());
  await page.goto(`${base}/rehearsal`);
  await page.waitForFunction(()=>window.rehearsalReady);
  const result=await page.evaluate(async ({start,end,width,height})=>{
    const canvas=document.querySelector('canvas');
    Object.assign(canvas.style,{position:'fixed',top:'0',left:'0',width:width+'px',height:height+'px',borderRadius:'0'});
    const encoded=[];let encodeError;
    const encoder=new VideoEncoder({output(chunk){const bytes=new Uint8Array(chunk.byteLength);chunk.copyTo(bytes);encoded.push(bytes.toBase64());},error(e){encodeError=e;}});
    encoder.configure({codec:'avc1.640028',width,height,framerate:30,bitrate:16000000,
      hardwareAcceleration:'prefer-hardware',latencyMode:'quality',avc:{format:'annexb'}});
    for(let frame=start;frame<end;frame++){
      if(encodeError) throw encodeError;
      window.drawExportFrame(frame*2);
      const timestamp=Math.round(frame*1000000/30);
      const duration=Math.round((frame+1)*1000000/30)-timestamp;
      const video=new VideoFrame(canvas,{timestamp,duration});
      encoder.encode(video,{keyFrame:frame===start||frame%60===0});video.close();
      if(encoder.encodeQueueSize>7) await new Promise(resolve=>encoder.addEventListener('dequeue',resolve,{once:true}));
    }
    await encoder.flush();if(encodeError)throw encodeError;encoder.close();return encoded;
  },{start,end,width,height});
  assert.equal(result.length,end-start);assert.deepEqual(errors,[]);
  const file=await open(output,'wx');
  try {for(const frame of result) await file.writeFile(Buffer.from(frame,'base64'));}
  finally {await file.close();}
  console.log(JSON.stringify({frames:result.length,width,height,variant,output,note:'Diagnostic encode only; no export modified.'}));
} finally {await browser.close();}
