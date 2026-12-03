import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3305',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.bridge-anchor-row svg');const row=page.locator('.bridge-anchor-row[data-bridge-part="route_start"]'),input=page.getByRole('spinbutton',{name:'Bridge anchor route_start value'}),before=await page.locator('#position').innerText();assert.equal(await page.locator('.bridge-anchor-row').count(),3);assert.equal(await row.locator('circle').count(),0);await input.fill('-1.9');await row.getByRole('button',{name:'Key at playhead'}).click();await page.waitForTimeout(1200);assert.equal(await row.locator('circle').count(),1);assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await row.locator('circle').count(),0);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Bridge anchor inputs: independent curves, key and undo passed without seeking.');
