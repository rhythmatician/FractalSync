import assert from 'node:assert/strict';
import {chromium} from '../../frontend/node_modules/playwright/index.mjs';
const base=process.argv[2]??'http://127.0.0.1:3192';
const response=await fetch(base+'/__recovered-zoom-splines.json');assert.ok(response.ok);const splines=await response.json();assert.equal(splines.length,2);
const browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(base+'/choreography');await page.waitForSelector('td[data-row="0"][data-scene="0"]');
 for(const id of ['intro-zoom','chorus2-handoff-zoom']) {
  const markers=page.locator(`.source-node[data-spline="${id}"]`);await markers.first().waitFor();assert.equal(await markers.count(),2);
  for(const [i,label] of ['start','end'].entries()) {const marker=markers.nth(i);assert.match(await marker.getAttribute('aria-label'),new RegExp('Read-only.*'+label));assert.equal(await marker.evaluate(n=>n.tagName),'SPAN');}
 }
 assert.deepEqual(errors,[]);
} finally {await browser.close()}
console.log('Intro and Chorus 2 handoff source zoom endpoints are visible and read-only.');
