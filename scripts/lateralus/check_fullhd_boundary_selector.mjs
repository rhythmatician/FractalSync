import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3257',browser=await chromium.launch({headless:true});
try{
 const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(base+'/choreography');await page.waitForSelector('#grid td');await page.locator('#offline-boundary-panel > summary').click();const panel=page.locator('#offline-boundaries');await panel.getByText('Historical matched export: frozen clip handoff constraints').waitFor();const historical=await panel.innerText();assert.match(historical,/not been verified/);
 await page.locator('#offline-evidence-version').selectOption('fullhd');await panel.getByText('Source identities and renderer settings').click();const fullhd=await panel.innerText();assert.match(fullhd,/2026-11-30 full-HD export/);assert.match(fullhd,/2fc4b256aafbb140c7ce1b149ee4e433c7f5d127195a8b57d889970c63aa760e/);assert.match(fullhd,/not been verified/);assert.notEqual(fullhd,historical);assert.match(await page.locator('.offline-boundary-marker').first().getAttribute('aria-label'),/full-HD export/);
 await page.locator('#offline-evidence-version').selectOption('historical');assert.match(await panel.innerText(),/Historical matched export/);assert.deepEqual(errors,[]);
}finally{await browser.close()}
console.log('Historical and full-HD frozen boundary evidence switch independently; neither is marked active.');
