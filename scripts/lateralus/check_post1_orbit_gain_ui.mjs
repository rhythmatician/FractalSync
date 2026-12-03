import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3287',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.post1-orbit-gain-row svg');const row=page.locator('.post1-orbit-gain-row'),input=page.getByLabel('Post-chorus 1 radial gain');assert.equal(await input.inputValue(),'0.09');assert.match(await row.locator('th').getAttribute('title'),/retimed entrance and Verse 2 blend/);const before=await page.locator('#position').innerText();await input.fill('0.12');await row.getByRole('button',{name:'Set gain'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Post-chorus 1 radial gain').inputValue(),'0.12');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Post-chorus 1 radial gain').inputValue(),'0.09');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Post-chorus 1 radial gain: edit and undo passed without seeking.');
