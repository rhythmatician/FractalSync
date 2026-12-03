import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3320',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.chorus2-kick-zoom-row svg');const row=page.locator('.chorus2-kick-zoom-row'),input=page.getByLabel('Pre-chorus/Chorus 2 kick zoom gain'),before=await page.locator('#position').innerText();assert.equal(await row.locator('circle').count(),0);assert.match(await row.locator('th').getAttribute('title'),/continuous gain curve/);await input.fill('0.25');await row.getByRole('button',{name:'Key at playhead'}).click();await page.waitForTimeout(1200);assert.equal(await row.locator('circle').count(),1);assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await row.locator('circle').count(),0);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Continuous Pre-chorus/Chorus 2 kick zoom: key and undo passed without seeking.');
