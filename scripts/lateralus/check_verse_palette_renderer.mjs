import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3333';
const [score,meta,source]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__verse-palette.json'].map(p=>fetch(base+p).then(r=>{assert.ok(r.ok);return r.json()})));
const timing={verse1:[...source.timing['Verse 1']],verse2:[...source.timing['Verse 2']]};timing.verse1[0]+=.3;
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:[],verse_palette:timing};
const response=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(plan)});assert.ok(response.ok,await response.clone().text());const preview=await response.json();
const browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage();await page.goto(base+'/choreography');const child=page.frames().find(f=>f.url().includes('/rehearsal'));assert.ok(child);await child.locator('audio').waitFor();
 const select=async time=>{await child.locator('audio').evaluate((a,t)=>{a.currentTime=t},time);await child.waitForTimeout(250)};
 const tables=()=>child.locator('#verse-palette feComponentTransfer').evaluate(e=>[...e.children].map(n=>n.getAttribute('tableValues')));
 await select(99.6);const original=await tables();
 await page.evaluate(data=>document.querySelector('#preview').contentWindow.postMessage({type:'choreography-preview',score:data},location.origin),preview);await child.waitForTimeout(500);const edited=await tables();assert.notDeepEqual(edited,original);
 const expected=await child.evaluate(async timing=>{const m=await import('/src/wasm/orbit_synth_wasm.js');await m.default();const t=document.querySelector('audio').currentTime;const v=m.rehearsal_verse_palette(1,t,new Float64Array(timing));return [0,1,2].map(i=>Array.from(v.slice(4*i,4*i+4),x=>x.toFixed(4)).join(' '))},timing.verse1);assert.deepEqual(edited,expected);
 await select(124.05);assert.notEqual(await child.locator('canvas').first().evaluate(c=>c.style.filter),'url("#verse-palette")');
 await page.evaluate(data=>document.querySelector('#preview').contentWindow.postMessage({type:'choreography-preview',score:data},location.origin),score);await select(99.6);assert.deepEqual(await tables(),original);
 console.log('Verse palette renderer: edited actual-time tables, cue exit and default restore passed.');
}finally{await browser.close()}
