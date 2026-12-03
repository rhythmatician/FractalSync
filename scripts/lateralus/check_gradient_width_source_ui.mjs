import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3282',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.gradient-width-source-row svg');
 const svg=page.locator('.gradient-width-source-row svg'),nodes=page.locator('.gradient-width-source-row circle');assert.equal(await nodes.count(),4);assert.match(await nodes.first().getAttribute('aria-label'),/ncycle 32/);assert.equal(await page.locator('.gradient-width-source-row rect').count(),2);
 const before=await page.locator('#position').innerText(),value=await nodes.first().getAttribute('cy');await svg.scrollIntoViewIfNeeded();await page.locator('.gridwrap').evaluate(e=>e.scrollLeft=3000);await nodes.first().focus();const response=page.waitForResponse(r=>r.url().endsWith('/__choreography-preview')&&r.request().method()==='POST');await page.keyboard.press('ArrowUp');const result=await response;assert.ok(result.ok());const score=await result.json();assert.ok(score.presentation?.gradient_width?.values?.length>0);await page.waitForTimeout(700);assert.notEqual(await nodes.first().getAttribute('cy'),value);assert.equal(await page.locator('#position').innerText(),before);assert.equal(await page.locator('#error').innerText(),'');
 await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await nodes.first().getAttribute('cy'),value);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Gradient width: endpoint edit sends Rust stream; handoffs, undo and no seek pass.');
