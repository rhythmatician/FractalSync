import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3192';
const [reference,comparison]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__verse2-ab.json').then(r=>{assert.ok(r.ok);return r.json()})]);
assert.equal(comparison.reference_sha256,comparison.expected_reference_sha256);
assert.equal(comparison.sample_rate_hz,reference.fps);
assert.equal(comparison.first_frame,10721);
assert.equal(comparison.full_candidate.length,1492);
let changed=0;
for(let i=0;i<comparison.full_candidate.length;i++){
  const frame=reference.frames[comparison.first_frame+i],a=comparison.original_path_only[i],b=comparison.candidate_path_only[i],full=comparison.full_candidate[i];
  for(let j=0;j<2;j++)assert.ok(Math.abs((full[j]-frame[j])-(b[j]-a[j]))<1e-13,'recorded Drive must be identical');
  if(full[0]!==frame[0]||full[1]!==frame[1])changed++;
}
assert.ok(changed>0);
const browser=await chromium.launch({headless:true});
try{
  const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(base+'/verse2-ab');await page.waitForFunction(()=>document.querySelector('#status')?.textContent.includes('original full c'));
  await page.frameLocator('iframe').locator('body').evaluate(()=>window.addEventListener('message',e=>{if(e.data?.type==='choreography-preview')window.testComparison=e.data.score}));
  const audio=page.frameLocator('iframe').locator('audio');
  await page.locator('#start').click();await page.waitForFunction(()=>document.querySelector('iframe').contentDocument.querySelector('audio').currentTime>178);
  await audio.evaluate(a=>a.play());await page.waitForTimeout(400);
  const before=await audio.evaluate(a=>({t:a.currentTime,paused:a.paused}));
  await page.locator('[data-version="candidate"]').click();await page.waitForTimeout(400);
  const after=await audio.evaluate(a=>({t:a.currentTime,paused:a.paused}));
  assert.equal(before.paused,false);assert.equal(after.paused,false);assert.ok(after.t>before.t,'switch must not restart audio');
  for(const [name,key] of [['original_path','original_path_only'],['candidate_path','candidate_path_only'],['original',null]]){
    await page.locator(`[data-version="${name}"]`).click();assert.equal(await page.locator(`[data-version="${name}"]`).getAttribute('aria-pressed'),'true');
    await page.waitForTimeout(50);
    const score=await page.frameLocator('iframe').locator('body').evaluate(()=>window.testComparison);
    const at=comparison.first_frame+25;
    assert.deepEqual(score.frames[at].slice(0,2),key?comparison[key][25]:reference.frames[at].slice(0,2));
    assert.deepEqual(score.frames[at].slice(2),reference.frames[at].slice(2));
    assert.deepEqual(score.frames[comparison.first_frame-1],reference.frames[comparison.first_frame-1]);
  }
  assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log(`A/B: ${changed} changed c frames; preserved Drive, playback position, and approved reference.`);
