import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3312',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.chorus2-handoff-timing-row svg');const row=page.locator('.chorus2-handoff-timing-row'),start=page.getByLabel('Chorus 2 zoom start seconds'),before=await page.locator('#position').innerText();assert.equal(await start.inputValue(),'246.98');assert.match(await row.locator('th').getAttribute('title'),/endpoint/);await start.fill('246.9');await row.getByRole('button',{name:'Set timing'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Chorus 2 zoom start seconds').inputValue(),'246.9');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Chorus 2 zoom start seconds').inputValue(),'246.98');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Chorus 2 handoff timing: edit and undo passed without seeking.');
