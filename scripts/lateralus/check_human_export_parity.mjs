// Compare the archived full-song export's Human rendering against the rehearsal.
// Requires the original local snapshot and a running matching rehearsal server.
import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {homedir} from 'node:os';
import {join} from 'node:path';

const base=process.argv[2]??'http://127.0.0.1:3192';
const snapshot=process.argv[3]??join(homedir(),'Downloads/Lateralus choreography snapshot - final cardioid run');
const [oldHtml,score,shader,newHtml,currentScore]=await Promise.all([
  readFile(join(snapshot,'rehearsal.html'),'utf8'),readFile(join(snapshot,'rehearsal.json')),
  readFile(join(snapshot,'julia-rehearsal.frag')),readFile(new URL('./rehearsal.html',import.meta.url),'utf8'),
  fetch(base+'/__rehearsal.json').then(r=>r.json())
]);
assert.equal(createHash('sha256').update(score).digest('hex'),'555b71e5a38143094b5fee693aa46ff7c127335f8833cea6c64f7327e82ee405');
const archivedScore=JSON.parse(score);
for(let i=395*60;i<402*60;i++)assert.deepEqual(archivedScore.frames[i],currentScore.frames[i]);
const browser=await chromium.launch({headless:true,args:['--ignore-gpu-blocklist','--enable-unsafe-swiftshader']});
async function setup(html,archived){
  const page=await browser.newPage({viewport:{width:960,height:600}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  html=html.replace('const t=audio.currentTime,k=','const t=window.exportTime??audio.currentTime,k=')
    .replace('window.rehearsalReady=true;',`window.drawExportFrame=(index)=>{window.exportTime=(index+.01)/score.fps;draw()};window.rehearsalReady=true;`);
  assert.ok(html.includes('window.drawExportFrame')&&html.includes('window.exportTime??'));
  await page.route('**/rehearsal',r=>r.fulfill({body:html,contentType:'text/html'}));
  await page.route('**/__rehearsal.json',r=>r.fulfill({body:score,contentType:'application/json'}));
  if(archived)await page.route('**/api/shader/julia.frag',r=>r.fulfill({body:shader,contentType:'text/plain'}));
  await page.route('**/__studio.mp3',r=>r.abort());
  await page.goto(base+'/rehearsal');await page.waitForFunction(()=>window.rehearsalReady);
  return {page,errors};
}
try{
  const a=await setup(oldHtml,true),b=await setup(newHtml,false);
  for(const t of [396,397.5,398.5,399,400,400.9,401.5]){
    await a.page.evaluate(i=>window.drawExportFrame(i),Math.round(t*60));
    await b.page.evaluate(i=>window.drawExportFrame(i),Math.round(t*60));
    assert.deepEqual(await a.page.locator('canvas').first().screenshot(),await b.page.locator('canvas').first().screenshot(),`canvas differs at ${t}`);
  }
  assert.deepEqual([...a.errors,...b.errors],[]);
  console.log('Seven Human frames match the archived export page and shader byte-for-byte.');
}finally{await browser.close()}
