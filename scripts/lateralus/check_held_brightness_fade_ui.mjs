import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3830',browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];
 page.on('pageerror',error=>errors.push(error.message));
 await page.goto(base+'/choreography');await page.waitForSelector('.held-brightness-fade-row svg');
 const input=page.getByRole('spinbutton',{name:'Held brightness fade scale'}),row=input.locator('xpath=../..');
 assert.equal(await input.inputValue(),'0.55');
 const position=await page.locator('#position').innerText();
 await input.fill('0.8');await row.getByRole('button',{name:'Set scale'}).click();
 const trace=page.locator('polyline[aria-label="Held brightness fade Drive change from reference"]');
 await trace.waitFor();await page.waitForTimeout(1500);
 const changed=await trace.getAttribute('points');
 const automation=page.locator('polyline[aria-label="Held brightness fade Automation change from reference"]');
 await automation.waitFor();const changedAutomation=await automation.getAttribute('points');
 assert.equal(await page.locator('#error').innerText(),'');assert.equal(await page.locator('#position').innerText(),position);
 await page.keyboard.press('Control+z');
 await page.waitForFunction(previous=>document.querySelector('polyline[aria-label="Held brightness fade Drive change from reference"]')?.getAttribute('points')!==previous,changed);
 assert.equal(await page.getByRole('spinbutton',{name:'Held brightness fade scale'}).inputValue(),'0.55');
 assert.notEqual(await trace.getAttribute('points'),changed);assert.notEqual(await automation.getAttribute('points'),changedAutomation);assert.deepEqual(errors,[]);
 console.log('Held brightness fade Drive: trace, edit and undo passed without seeking.');
} finally {await browser.close()}
