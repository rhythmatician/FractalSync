import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3314',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.finale-camera-advance-row svg');const row=page.locator('.finale-camera-advance-row'),input=page.getByLabel('Finale camera advance seconds'),before=await page.locator('#position').innerText();assert.equal(await input.inputValue(),'0.75');assert.match(await row.locator('th').getAttribute('title'),/linear interpolation/);await input.fill('0');await row.getByRole('button',{name:'Set advance'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Finale camera advance seconds').inputValue(),'0');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Finale camera advance seconds').inputValue(),'0.75');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Finale camera advance: paired source, edit and undo passed without seeking.');
