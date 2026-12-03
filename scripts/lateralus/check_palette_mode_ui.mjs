import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3271',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.palette-mode-source-row svg');const nodes=page.locator('.palette-mode-source-row circle');assert.equal(await nodes.count(),12);assert.match(await nodes.first().getAttribute('aria-label'),/Default.*initial time fixed/);
 const position=await page.locator('#position').innerText();await nodes.nth(1).focus();await page.keyboard.press('Enter');await page.getByLabel('Stored palette choice').selectOption('4');await page.locator('.palette-mode-source-row button').click();await page.waitForTimeout(1200);assert.match(await nodes.nth(1).getAttribute('aria-label'),/Rainbow/);assert.equal(await page.locator('#position').innerText(),position);assert.equal(await page.locator('#error').innerText(),'');
 await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.match(await nodes.nth(1).getAttribute('aria-label'),/Dark grayscale/);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Stored palette mode: exact source steps, choice edit and undo passed without seeking.');
