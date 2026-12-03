import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3306',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.swing-start-row svg');const row=page.locator('.swing-start-row'),input=page.getByLabel('Swing start offset real'),before=await page.locator('#position').innerText();assert.equal(await input.inputValue(),'0');assert.match(await row.locator('th').getAttribute('title'),/recorded camera stays fixed/);await input.fill('0.001');await row.getByRole('button',{name:'Set offset'}).click();await page.waitForTimeout(1200);assert.equal(await page.getByLabel('Swing start offset real').inputValue(),'0.001');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByLabel('Swing start offset real').inputValue(),'0');assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Swing start offset: source fade, edit and undo passed without seeking.');
