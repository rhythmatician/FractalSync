import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3283',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.finale-phase-sweep-row svg');
 const row=page.locator('.finale-phase-sweep-row'),input=page.getByLabel('Finale phase sweep total cycles');assert.equal(await input.inputValue(),'1');assert.match(await row.locator('th').getAttribute('title'),/frozen deep-zoom/);const before=await page.locator('#position').innerText();await input.fill('2');await row.getByRole('button',{name:'Set cycles'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Finale phase sweep total cycles').inputValue(),'2');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);
 await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Finale phase sweep total cycles').inputValue(),'1');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Finale sweep: source lane, cycle edit, held tail and undo passed without seeking.');
