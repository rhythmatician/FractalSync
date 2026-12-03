import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3311',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.human-runaway-row svg');const row=page.locator('.human-runaway-row'),input=page.getByLabel('Human runaway amplitude'),before=await page.locator('#position').innerText();assert.equal(await input.inputValue(),'0.012');assert.match(await row.locator('th').getAttribute('title'),/velocity and acceleration do not match/);await input.fill('0.0121');await row.getByRole('button',{name:'Set amplitude'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Human runaway amplitude').inputValue(),'0.0121');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Human runaway amplitude').inputValue(),'0.012');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Human runaway amplitude: source, edit and undo passed without seeking.');
