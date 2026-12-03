import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3316',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.post2-fade-timing-row svg');const row=page.locator('.post2-fade-timing-row'),input=page.getByLabel('Post-chorus 2 zoom fade start'),before=await page.locator('#position').innerText();assert.equal(await input.inputValue(),'271.71');assert.match(await row.locator('th').getAttribute('title'),/unified/);await input.fill('271.7');await row.getByRole('button',{name:'Set fade'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Post-chorus 2 zoom fade start').inputValue(),'271.7');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Post-chorus 2 zoom fade start').inputValue(),'271.71');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Post 2 zoom fade timing: edit and undo passed without seeking.');
