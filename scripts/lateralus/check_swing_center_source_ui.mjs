import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3274',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.swing-center-source-row svg');
 const rows=page.locator('.swing-center-source-row'),nodes=rows.first().locator('circle');assert.equal(await rows.count(),2);assert.equal(await nodes.count(),2);assert.equal(await rows.first().locator('rect').count(),2);assert.match(await nodes.first().getAttribute('aria-label'),/Swing center entry start/);
 const before=await page.locator('#position').innerText(),value=await nodes.first().getAttribute('cy');await nodes.first().focus();await page.keyboard.press('ArrowUp');await page.waitForTimeout(1200);assert.notEqual(await nodes.first().getAttribute('cy'),value);assert.equal(await page.locator('#position').innerText(),before);assert.equal(await page.locator('#error').innerText(),'');await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await nodes.first().getAttribute('cy'),value);
 const target=page.getByLabel('Swing center target real'),original=await target.inputValue();await target.fill('-0.73');await rows.first().getByRole('button',{name:'Set target'}).click();await page.waitForTimeout(1200);assert.equal(await page.locator('#error').innerText(),'');await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Swing center target real').inputValue(),original);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Swing center: separate progress, target edits, visible handoffs and undo passed without seeking.');
