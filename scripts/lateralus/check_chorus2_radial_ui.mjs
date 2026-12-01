import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3291',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.chorus2-radial-row svg');const row=page.locator('.chorus2-radial-row'),input=page.getByLabel('Chorus 2 radial scale');assert.equal(await input.inputValue(),'1');assert.match(await row.locator('th').getAttribute('title'),/camera tracker follows/);const before=await page.locator('#position').innerText();await input.fill('1.01');await row.getByRole('button',{name:'Set scale'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Chorus 2 radial scale').inputValue(),'1.01');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Chorus 2 radial scale').inputValue(),'1');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Chorus 2 radial scale: source, edit and undo passed without seeking.');
