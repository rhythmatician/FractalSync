import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3192';
const browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage();let errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/choreography');await page.waitForFunction(()=>!document.querySelector('#verse2-routing-controls').hidden,{timeout:30000});
 await page.locator('#verse2-routing-panel summary').click();
 const high=page.locator('[data-verse2-field="high_gain"]');assert.equal(await high.inputValue(),'0.38');
 assert.ok(await page.locator('[data-verse2-field="hihat_gain"]').isDisabled());
 async function changeAndWait(action){const response=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST',{timeout:120000});await action();const r=await response;return {status:r.status(),body:await r.text(),request:r.request().postDataJSON()};}
 let result=await changeAndWait(async()=>{await high.fill('0.55');await high.dispatchEvent('change')});assert.equal(result.status,200,result.body);assert.equal(result.request.verse2_routing.high_gain,.55);
 result=await changeAndWait(()=>page.locator('#verse2-routing-mode').selectOption('timeline'));assert.equal(result.status,200,result.body);
 const audio=page.frameLocator('#preview').locator('audio');await audio.evaluate(el=>{el.currentTime=190;el.dispatchEvent(new Event('timeupdate'))});
 await page.locator('[data-verse2-field="high_gain"]').fill('.72');
 result=await changeAndWait(()=>page.locator('[data-verse2-set="high_gain"]').click());assert.equal(result.status,200,result.body);assert.ok(result.request.verse2_routing.timeline.high_gain.some(k=>Math.abs(k.time-190)<.02&&k.value===.72));
 await page.locator('#undo').click();await page.waitForTimeout(250);assert.ok(!(await page.locator('#verse2-routing-fields').innerText()).includes('2 keys'));
 result=await changeAndWait(()=>page.locator('#verse2-routing-reset').click());assert.equal(result.status,200,result.body);assert.equal(result.request.verse2_routing,undefined);
 await page.route('**/__choreography-preview',route=>route.fulfill({status:400,body:'Verse 2 routing cannot be combined with overlapping seed/path edits'}),{times:1});
 await high.fill('.6');await high.dispatchEvent('change');await page.waitForFunction(()=>document.querySelector('#verse2-routing-error').textContent.includes('overlapping seed/path edits'));
 assert.deepEqual(errors,[]);console.log('Verse 2 UI: defaults, fixed gain, timed keyframe, undo and reset passed.');
} finally {await browser.close();}
