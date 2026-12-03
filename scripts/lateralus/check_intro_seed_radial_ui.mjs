import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3288',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.intro-seed-radial-row svg');const row=page.locator('.intro-seed-radial-row'),input=page.getByLabel('Intro radial gain');assert.equal(await input.inputValue(),'0.19');assert.match(await row.locator('th').getAttribute('title'),/guitar-swell arrival/);const before=await page.locator('#position').innerText();await input.fill('0.25');await row.getByRole('button',{name:'Set gain'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Intro radial gain').inputValue(),'0.25');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Intro radial gain').inputValue(),'0.19');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Intro radial gain: source, edit and undo passed without seeking.');
