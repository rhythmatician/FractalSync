import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3270',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.intro-zoom-source-row svg');
 const svg=page.locator('.intro-zoom-source-row svg'),nodes=page.locator('.intro-zoom-source-row circle');assert.equal(await nodes.count(),2);assert.match(await nodes.first().getAttribute('aria-label'),/Intro zoom start/);assert.equal(await page.locator('.intro-zoom-source-row rect').count(),1);
 const before=await page.locator('#position').innerText(),value=await nodes.last().getAttribute('cy');await svg.scrollIntoViewIfNeeded();await nodes.last().focus();await page.keyboard.press('ArrowUp');await page.waitForTimeout(1200);assert.notEqual(await nodes.last().getAttribute('cy'),value);assert.equal(await page.locator('#position').innerText(),before);assert.equal(await page.locator('#error').innerText(),'');
 await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await nodes.last().getAttribute('cy'),value);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Intro zoom: editable endpoint, visible outgoing handoff and undo passed without seeking.');
