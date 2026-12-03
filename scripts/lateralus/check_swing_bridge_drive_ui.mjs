import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';

const base=process.argv[2]??'http://127.0.0.1:3810',browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/choreography');
 await page.waitForSelector('.swing-brightness-low-row svg');
 const input=page.getByRole('spinbutton',{name:'Swing entrance brightness low scale'}),row=input.locator('xpath=../..');
 const before=await page.locator('#position').innerText();
 await input.fill('.13');await row.getByRole('button',{name:'Set scale'}).click();
 const trace=page.locator('polyline[aria-label="Bridge future-target Drive change from reference"]');
 await trace.waitFor();await page.waitForTimeout(1500);
 const changed=await trace.getAttribute('points');
 assert.equal(await page.locator('#error').innerText(),'');
 assert.equal(await page.locator('#position').innerText(),before);
 await page.keyboard.press('Control+z');await page.waitForTimeout(1500);
 assert.equal(await page.getByRole('spinbutton',{name:'Swing entrance brightness low scale'}).inputValue(),'0.126');
 assert.notEqual(await trace.getAttribute('points'),changed);
 assert.deepEqual(errors,[]);
 console.log('Swing brightness Drive: bridge trace, edit and undo passed without seeking.');
} finally {await browser.close()}
