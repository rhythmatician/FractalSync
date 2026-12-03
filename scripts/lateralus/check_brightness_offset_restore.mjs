import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3253',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/choreography');await page.waitForSelector('.brightness-offset-row svg');
 const score=await page.evaluate(()=>fetch('/__rehearsal.json').then(r=>r.json()));
 async function post(action){const wait=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST',{timeout:120000});await action();const r=await wait;if(!r.ok())throw Error(await r.text());return {score:await r.json(),plan:r.request().postDataJSON()}}
 async function add(time,value){const svg=page.locator('.brightness-offset-row svg');await svg.evaluate((el,{time,value,duration})=>{const r=el.getBoundingClientRect(),scale=Number(el.getAttribute('width'))/duration;el.dispatchEvent(new MouseEvent('dblclick',{bubbles:true,clientX:r.left+time*scale,clientY:r.top+46-value*46}));},{time,value,duration:score.frames.length/score.fps});}
 await post(()=>add(296,.1));let done=await post(()=>add(298,-.1));const saved=done.score.frames,keys=done.plan.brightness_offset.keyframes;
 assert.ok(keys[0].time<297&&keys[1].time>297,'keys must cross the scene marker');
 const marker=297*score.fps;assert.ok(Math.abs((saved[marker-1][7]-score.frames[marker-1][7])-(saved[marker+1][7]-score.frames[marker+1][7]))<.01,'offset remains continuous across the cue');
 await post(async()=>{await page.locator('header h1').click();await page.keyboard.press('Control+z')});done=await post(async()=>{await page.keyboard.press('Control+Shift+z')});assert.deepEqual(done.score.frames,saved,'redo restores preview');
 await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('saved in this browser'));
 const restored=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST',{timeout:120000});await page.reload();const response=await restored;if(!response.ok())throw Error(await response.text());assert.deepEqual((await response.json()).frames,saved,'reopened preview matches');
 await page.waitForSelector('.brightness-offset-row circle[data-id]');const ids=await page.locator('.brightness-offset-row circle[data-id]').evaluateAll(xs=>xs.map(x=>x.dataset.id));assert.deepEqual(ids,keys.map(k=>k.id),'stable node identities survive reopen');
 assert.deepEqual(errors,[]);console.log('Continuous brightness: cross-cue save, undo/redo and reopened preview passed.');
}finally{await browser.close()}
