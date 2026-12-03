import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3315',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.outro-roll-timing-row svg');const row=page.locator('.outro-roll-timing-row'),input=page.getByLabel('Outro roll start seconds'),before=await page.locator('#position').innerText();assert.equal(await input.inputValue(),'527');assert.match(await row.locator('th').getAttribute('title'),/inherited/);await input.fill('526.9');await row.getByRole('button',{name:'Set timing'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Outro roll start seconds').inputValue(),'526.9');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Outro roll start seconds').inputValue(),'527');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Outro roll timing: source, edit and undo passed without seeking.');
