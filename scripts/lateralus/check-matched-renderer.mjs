// Diagnostic only: compare current renderer output with archived handoff video.
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { promisify } from 'node:util';
import { createHash } from 'node:crypto';
import { chromium } from '../../frontend/node_modules/playwright/index.mjs';

const [snapshot, archivedPre, ffmpeg, base='http://127.0.0.1:3192'] = process.argv.slice(2);
if (!snapshot || !archivedPre || !ffmpeg) throw Error('usage: node check-matched-renderer.mjs SNAPSHOT ARCHIVED_PRE_H264 FFMPEG [SERVER]');
const run=promisify(execFile), hash=x=>createHash('sha256').update(x).digest('hex');
const [score,pageHtml,shader,evidence,rendererSource,archivedBytes]=await Promise.all([
  readFile(`${snapshot}/rehearsal.json`),readFile(`${snapshot}/rehearsal.html`,'utf8'),
  readFile(`${snapshot}/julia-rehearsal.frag`),
  readFile(new URL('../../docs/research/lateralus/offline-join-nodes.json',import.meta.url)).then(x=>JSON.parse(x)),
  readFile(new URL('../../frontend/src/lib/juliaRenderer.ts',import.meta.url)),
  readFile(archivedPre),
]);
assert.equal(hash(score),evidence.matched_export_score_sha256);
assert.equal(hash(Buffer.from(pageHtml)),evidence.matched_export_page_sha256);
assert.equal(hash(shader),evidence.matched_export_shader_sha256);
const html=pageHtml.replace('const t=audio.currentTime,k=','const t=window.exportTime??audio.currentTime,k=')
  .replace('window.rehearsalReady=true;',`window.drawExportFrame=(index)=>{window.exportTime=(index+.01)/score.fps;draw();};window.rehearsalReady=true;`);
assert.ok(html.includes('window.drawExportFrame')&&html.includes('window.exportTime??'));
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--ignore-gpu-blocklist','--enable-unsafe-swiftshader','--disable-background-timer-throttling']});
try {
  const page=await browser.newPage({viewport:{width:960,height:540},deviceScaleFactor:1});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/rehearsal',route=>route.fulfill({body:html,contentType:'text/html'}));
  await page.route('**/__rehearsal.json',route=>route.fulfill({body:score,contentType:'application/json'}));
  await page.route('**/api/shader/julia.frag',route=>route.fulfill({body:shader,contentType:'text/plain'}));
  await page.route('**/__studio.mp3',route=>route.abort());
  await page.goto(`${base}/rehearsal`);
  await page.waitForFunction(()=>window.rehearsalReady,{timeout:30000});
  const renderer=await page.evaluate(()=>{const gl=document.querySelector('canvas').getContext('webgl');const info=gl.getExtension('WEBGL_debug_renderer_info');return info?gl.getParameter(info.UNMASKED_RENDERER_WEBGL):'unavailable';});
  await page.evaluate(()=>Object.assign(document.querySelector('canvas').style,
    {position:'fixed',top:'0',left:'0',width:'960px',height:'540px',borderRadius:'0'}));
  const checks=[];
  for(const archivedFrame of [0,30,117]) {
    const {stdout}=await run(ffmpeg,['-v','error','-f','h264','-i',archivedPre,
      '-vf',`select='eq(n,${archivedFrame})'`,'-frames:v','1','-f','image2pipe','-vcodec','png','pipe:1'],
      {encoding:'buffer',maxBuffer:16*1024*1024});
    const result=await page.evaluate(async ({encoded,scoreFrame})=>{
      const reference=await createImageBitmap(await (await fetch(`data:image/png;base64,${encoded}`)).blob());
      const compare=document.createElement('canvas');compare.width=960;compare.height=540;
      const ctx=compare.getContext('2d',{willReadFrequently:true});
      ctx.drawImage(reference,0,0);const expected=ctx.getImageData(0,0,960,540).data;
      const comparisons=[];
      for(const offset of [-4,-2,0,2,4]){
        window.drawExportFrame(scoreFrame+offset);
        ctx.clearRect(0,0,960,540);ctx.drawImage(document.querySelector('canvas'),0,0);
        const actual=ctx.getImageData(0,0,960,540).data;
        let sum=0,square=0,count=0,over32=0;
        for(let i=0;i<actual.length;i+=4)for(let j=0;j<3;j++){
          const diff=Math.abs(actual[i+j]-expected[i+j]);sum+=diff;square+=diff*diff;over32+=diff>32?1:0;count++;
        }
        comparisons.push({offset,meanAbsolute:sum/count,rootMeanSquare:Math.sqrt(square/count),fractionOver32:over32/count});
      }
      return comparisons;
    },{encoded:stdout.toString('base64'),scoreFrame:(14378+archivedFrame)*2});
    checks.push({archivedFrame,scoreFrame:(14378+archivedFrame)*2,comparisons:result});
  }
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({renderer,browser_version:browser.version(),renderer_source_sha256:hash(rendererSource),
    archived_pre_sha256:hash(archivedBytes),matched_score_sha256:hash(score),matched_shader_sha256:hash(shader),checks,
    note:'Lossy encoded frame comparison; not a mathematical renderer guarantee.'}));
} finally { await browser.close(); }
