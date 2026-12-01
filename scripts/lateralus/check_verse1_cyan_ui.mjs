import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3326',browser=await chromium.launch({headless:true});
try {
  const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];
  page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.verse1-cyan-row svg');
  const row=page.locator('.verse1-cyan-row'),input=page.getByRole('spinbutton',{name:'Verse cyan gain'});assert.equal(await input.inputValue(),'0.48');assert.match(await row.locator('th').getAttribute('title'),/Pre-chorus 2/);
  const before=await page.locator('#position').innerText();await input.fill('0.6');await row.getByRole('button',{name:'Set gain'}).click();await page.waitForTimeout(1200);
  assert.equal(await page.getByRole('spinbutton',{name:'Verse cyan gain'}).inputValue(),'0.6');assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);
  await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await page.getByRole('spinbutton',{name:'Verse cyan gain'}).inputValue(),'0.48');
  await page.getByRole('spinbutton',{name:'Verse cyan gain'}).fill('0.6');await row.getByRole('button',{name:'Key at playhead'}).click();await page.waitForTimeout(1200);assert.equal(await row.locator('circle').count(),1);assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),before);await page.keyboard.press('Control+z');await page.waitForTimeout(1000);assert.equal(await row.locator('circle').count(),0);assert.deepEqual(errors,[]);
} finally {await browser.close()}
console.log('Verse cyan fixed gain: edit and undo passed without seeking.');
