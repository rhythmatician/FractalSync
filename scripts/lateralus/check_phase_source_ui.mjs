import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3255',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('.phase-source-row svg');
 const svg=page.locator('.phase-source-row svg'),nodes=page.locator('.phase-source-row circle');assert.equal(await nodes.count(),2);assert.match(await nodes.first().getAttribute('aria-label'),/Locked stored phase start/);assert.match(await nodes.last().getAttribute('aria-label'),/Locked stored phase end/);
 const before=await page.locator('#position').innerText();await svg.scrollIntoViewIfNeeded();await page.locator('.gridwrap').evaluate(e=>e.scrollLeft=2900);const box=await svg.boundingBox();await page.mouse.dblclick(box.x+384*8,box.y+30);await page.waitForTimeout(1000);assert.equal(await nodes.count(),3);assert.equal(await page.locator('#position').innerText(),before);
 await page.keyboard.press('Control+z');await page.waitForTimeout(900);assert.equal(await nodes.count(),2);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Swing stored phase: locked endpoints, interior edit and undo passed without seeking.');
