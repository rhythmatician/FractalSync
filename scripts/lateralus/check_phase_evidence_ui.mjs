import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3192';
const [{artifacts},reference]=await Promise.all([fetch(base+'/__palette-phase-evidence.json').then(r=>r.json()),fetch(base+'/__rehearsal.json').then(r=>r.json())]);
assert.equal(artifacts.length,8);
let checked=0;
for(const part of artifacts){
  for(const [key,firstKey,column] of [['phase','first_frame',5],['phase','phase_first_frame',5],['fill_phase','fill_phase_first_frame',5],['saturation','saturation_first_frame',6],['saturation','first_frame',6]]){
    if(!Array.isArray(part[key])||!Number.isInteger(part[firstKey]))continue;
    for(let i=0;i<part[key].length;i++){assert.ok(Math.abs(part[key][i]-reference.frames[part[firstKey]+i][column])<1e-10,`${part.kind} ${key} frame ${i}`);checked++}
  }
}
const browser=await chromium.launch({headless:true});
try{
  const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(base+'/choreography');await page.waitForSelector('td[data-row="8"][data-scene="13"]',{state:'attached'});
  assert.match(await page.locator('td[data-row="8"][data-scene="13"]').getAttribute('title'),/noncausal recorded evidence/);
  assert.match(await page.locator('td[data-row="8"][data-scene="18"]').getAttribute('title'),/page overlay/);
  assert.match(await page.locator('td[data-row="10"][data-scene="0"]').getAttribute('title'),/verified timed automation/);
  assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log(`Verified ${checked} recorded palette values and phase-lane provenance in the browser.`);
