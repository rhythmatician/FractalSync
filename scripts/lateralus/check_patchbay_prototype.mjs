import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3224',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1600,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/choreography');await page.waitForSelector('[data-cable="0"]',{state:'attached'});
 assert.match(await page.locator('#patchbay').innerText(),/Prototype data/);
 assert.match(await page.locator('#patchbay').innerText(),/session/);
 const reference=await page.evaluate(()=>fetch('/__rehearsal.json').then(r=>r.json()));
 const frame=page.frameLocator('#preview');await frame.locator('audio').evaluate(a=>{a.currentTime=10});
 await page.waitForTimeout(500);
 assert.match(await page.locator('[data-cable="0"]').getAttribute('class'),/is-active/);
 await page.locator('[data-cable="0"]').click();
 await page.locator('[data-strip="0"] [data-edit-gain]').click();
 await page.locator('.patch-gain-editor input').fill('0');await page.locator('.patch-gain-editor button').click();
 await page.waitForTimeout(100);
 assert.doesNotMatch(await page.locator('[data-cable="0"]').getAttribute('class'),/is-active/);
 const [download]=await Promise.all([page.waitForEvent('download'),page.locator('#download').click()]);let saved='';for await(const chunk of await download.createReadStream())saved+=chunk;
 const plan=JSON.parse(saved),response=await page.request.post(base+'/__choreography-preview',{data:plan});assert.ok(response.ok());const result=await response.json();assert.deepEqual(result.frames,reference.frames);
 assert.deepEqual(errors,[]);console.log('Session-only patch bay: active and zero-gain states visible; approved reference unchanged.');
}finally{await browser.close()}
