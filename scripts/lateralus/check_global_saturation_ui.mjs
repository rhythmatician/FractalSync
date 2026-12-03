import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3247',browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:1600,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/choreography');await page.waitForSelector('td[data-row="10"][data-scene="19"]',{state:'attached'});
 const nodes=page.locator('td[data-row="10"] .global-locked-node');assert.equal(await nodes.count(),3,'two curves share their actual 400.95 s endpoint');
 const reference=await page.evaluate(()=>fetch('/__rehearsal.json').then(r=>r.json()));
 await page.locator('td[data-row="10"][data-scene="19"]').click();
 const audio=page.frameLocator('#preview').locator('audio');await audio.evaluate(a=>{a.currentTime=399.5});
 await page.waitForFunction(()=>document.querySelector('#position').textContent.startsWith('6:39'),null,{timeout:30000});
 assert.match(await page.locator('#shared-brightness-control p').innerText(),/saturation.*overlay/i);
 await page.locator('#shared-brightness-value').fill('.4');let pending=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST');
 await page.locator('#shared-brightness-add').click();let response=await pending;if(!response.ok())throw Error(await response.text());
 let result=await response.json(),count=0;for(let i=0;i<result.frames.length;i++)if(result.frames[i][6]!==reference.frames[i][6]){count++;assert.ok(i/60>=397.2&&i/60<400.95);assert.deepEqual(result.frames[i].filter((_,j)=>j!==6),reference.frames[i].filter((_,j)=>j!==6))}assert.ok(count>100);
 assert.equal(await page.locator('td[data-row="10"] .global-automation-node').count(),1);
 pending=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST');await page.locator('header h1').click();await page.keyboard.press('Control+z');response=await pending;if(!response.ok())throw Error(await response.text());assert.deepEqual((await response.json()).frames,reference.frames);
 assert.deepEqual(errors,[]);console.log(`Shared saturation UI: three endpoints, ${count} edited frames, exact undo.`);
} finally {await browser.close()}
