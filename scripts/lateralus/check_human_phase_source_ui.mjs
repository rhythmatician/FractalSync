import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3268',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.human-phase-source-row svg');
 const svg=page.locator('.human-phase-source-row svg'),nodes=page.locator('.human-phase-source-row circle');assert.equal(await nodes.count(),2);assert.match(await nodes.first().getAttribute('aria-label'),/Human phase start.*cycles/);assert.equal(await page.locator('.human-phase-source-row rect').count(),2);
 const before=await page.locator('#position').innerText(),value=await nodes.first().getAttribute('cy');await svg.scrollIntoViewIfNeeded();await page.locator('.gridwrap').evaluate(e=>e.scrollLeft=3000);await nodes.first().focus();await page.keyboard.press('ArrowUp');await page.waitForTimeout(1200);assert.notEqual(await nodes.first().getAttribute('cy'),value);assert.equal(await page.locator('#position').innerText(),before);assert.equal(await page.locator('#error').innerText(),'');
 await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await nodes.first().getAttribute('cy'),value);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Human phase: editable endpoints, visible handoffs and undo passed without seeking.');
